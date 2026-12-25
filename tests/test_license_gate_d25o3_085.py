import unittest

from repo_ready.license_gate_d25o3_085 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    Component,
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
    denylist=frozenset({"AGPL-3.0-only"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only"}),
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
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), And((License("ISC"), License("Zlib"))))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Bison-exception-2.2 OR MIT"),
            Or((License("GPL-2.0-or-later", "Bison-exception-2.2"), License("MIT"))),
        )

    def test_license_ref_and_or_later_suffix(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-acme AND GPL-2.0+"),
            And((License("LicenseRef-acme"), License("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, expression: str) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(expression)

    def test_empty(self) -> None:
        self.assert_rejected("")
        self.assert_rejected("   ")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0")
        self.assert_rejected("MIT OR Apache-2.0)")
        self.assert_rejected("()")

    def test_dangling_operators(self) -> None:
        self.assert_rejected("MIT AND")
        self.assert_rejected("OR MIT")
        self.assert_rejected("MIT AND OR Apache-2.0")
        self.assert_rejected("GPL-2.0-only WITH")

    def test_unknown_operators(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0")
        self.assert_rejected("MIT and Apache-2.0")
        self.assert_rejected("MIT / Apache-2.0")
        self.assert_rejected("MIT & Apache-2.0")

    def test_with_requires_single_license(self) -> None:
        self.assert_rejected("(MIT OR GPL-2.0-only) WITH Classpath-exception-2.0")
        self.assert_rejected("GPL-2.0-only WITH (Classpath-exception-2.0)")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_precedence_changes_result(self) -> None:
        accepted = {"MIT"}
        self.assertTrue(evaluate_expression("MIT OR GPL-3.0-only AND AGPL-3.0-only", accepted))
        self.assertFalse(evaluate_expression("(MIT OR GPL-3.0-only) AND AGPL-3.0-only", accepted))

    def test_with_exception_matching(self) -> None:
        exact = {"GPL-2.0-only WITH Classpath-exception-2.0"}
        self.assertTrue(evaluate_expression("gpl-2.0-only WITH classpath-exception-2.0", exact))
        self.assertFalse(evaluate_expression("GPL-2.0-only", exact))
        self.assertTrue(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", {"GPL-2.0-only"}))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", {"MIT"})


class TestPolicyGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [Component("requests", "2.32.0", "Apache-2.0"), Component("click", "8.1.7", "BSD-3-Clause")],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])

    def test_or_picks_most_favourable_option(self) -> None:
        report = evaluate_inventory([Component("dual", "1.0", "AGPL-3.0-only OR MIT")], POLICY)
        self.assertEqual(report.decisions[0].decision, ALLOW)
        self.assertEqual(report.decisions[0].reasons, ("MIT is allowlisted",))

    def test_and_picks_least_favourable_option(self) -> None:
        report = evaluate_inventory([Component("combo", "1.0", "MIT AND AGPL-3.0-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.decision, DENY)
        self.assertEqual(report.decisions[0].reasons, ("AGPL-3.0-only is denylisted",))

    def test_copyleft_needs_review(self) -> None:
        report = evaluate_inventory([Component("lib", "1.0", "MIT AND LGPL-2.1-only")], POLICY)
        self.assertEqual(report.decision, REVIEW)
        self.assertFalse(report.passed)

    def test_with_exception_allowlisted_as_a_whole(self) -> None:
        report = evaluate_inventory(
            [
                Component("jdk-lib", "1.0", "GPL-2.0-only WITH Classpath-exception-2.0"),
                Component("other", "1.0", "GPL-2.0-only WITH Autoconf-exception-2.0"),
            ],
            POLICY,
        )
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, REVIEW])

    def test_unlisted_license_is_denied_by_default(self) -> None:
        report = evaluate_inventory([Component("odd", "1.0", "WTFPL")], POLICY)
        self.assertEqual(report.decision, DENY)
        lenient = LicensePolicy(allowlist=frozenset({"MIT"}), unlisted_decision=REVIEW)
        self.assertEqual(evaluate_inventory([Component("odd", "1.0", "WTFPL")], lenient).decision, REVIEW)

    def test_malformed_or_missing_expression_fails_closed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "broken", "version": "0.1", "license": "MIT XOR Apache-2.0"},
                {"name": "missing", "version": "0.2"},
                {"name": "fine", "version": "0.3", "license": "mit"},
            ],
            POLICY,
        )
        decisions = {d.component.name: d for d in report.decisions}
        self.assertEqual(decisions["broken"].decision, DENY)
        self.assertIn("invalid license expression", decisions["broken"].reasons[0])
        self.assertEqual(decisions["missing"].decision, DENY)
        self.assertEqual(decisions["fine"].decision, ALLOW)
        self.assertEqual([d.component.name for d in report.by_decision(DENY)], ["broken", "missing"])
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_invalid_unlisted_decision_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LicensePolicy(unlisted_decision="maybe")


if __name__ == "__main__":
    unittest.main()
