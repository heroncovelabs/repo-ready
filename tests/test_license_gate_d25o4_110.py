import unittest

from repo_ready.license_gate_d25o4_110 import (
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate,
    evaluate_component,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy.from_lists(
    allow=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only", "SSPL-1.0"],
    copyleft_review=["GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"],
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            And(Or(License("MIT"), License("Apache-2.0")), License("BSD-3-Clause")),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("((MIT AND (ISC OR Zlib)) OR GPL-3.0-only)")
        self.assertEqual(
            node,
            Or(And(License("MIT"), Or(License("ISC"), License("Zlib"))), License("GPL-3.0-only")),
        )

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(node, Or(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")))
        self.assertEqual(str(node.left), "GPL-2.0-only WITH Classpath-exception-2.0")

    def test_license_ref_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-Internal AND GPL-2.0+"),
            And(License("LicenseRef-Internal"), License("GPL-2.0+")),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, expression: str, message: str) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, message):
            parse_expression(expression)

    def test_empty(self) -> None:
        self.assert_rejected("   ", "empty")

    def test_unknown_operators(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assert_rejected("MIT and Apache-2.0", "unknown operator 'and'")
        self.assert_rejected("(MIT / Apache-2.0)", "unknown operator '/'")

    def test_dangling_operators(self) -> None:
        self.assert_rejected("MIT AND", "end of expression")
        self.assert_rejected("OR MIT", "got 'OR'")
        self.assert_rejected("MIT AND OR Apache-2.0", "got 'OR'")
        self.assert_rejected("MIT WITH", "end of expression")
        self.assert_rejected("MIT WITH AND", "got 'AND'")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0", "end of expression")
        self.assert_rejected("MIT OR Apache-2.0)", "unbalanced")
        self.assert_rejected("()", "got '\\)'")

    def test_invalid_identifier(self) -> None:
        self.assert_rejected("MIT AND Apache@2", "license identifier")

    def test_non_string(self) -> None:
        self.assert_rejected(None, "must be a string")  # type: ignore[arg-type]


class TestEvaluate(unittest.TestCase):
    def test_precedence_changes_result(self) -> None:
        self.assertTrue(evaluate("MIT OR Apache-2.0 AND GPL-3.0-only", {"MIT"}))
        self.assertFalse(evaluate("(MIT OR Apache-2.0) AND GPL-3.0-only", {"MIT"}))
        self.assertFalse(evaluate("MIT OR Apache-2.0 AND GPL-3.0-only", {"Apache-2.0"}))

    def test_case_insensitive_identifiers(self) -> None:
        self.assertTrue(evaluate("mit", {"MIT"}))

    def test_with_exception_matching(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(evaluate(expression, {"GPL-2.0-only WITH Classpath-exception-2.0"}))
        self.assertTrue(evaluate(expression, {"GPL-2.0-only"}))
        self.assertFalse(evaluate("GPL-2.0-only", {"GPL-2.0-only WITH Classpath-exception-2.0"}))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate("MIT OR", {"MIT"})


class TestPolicyGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [{"name": "requests", "license": "Apache-2.0"}, {"name": "click", "license": "BSD-3-Clause"}],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow"])

    def test_or_picks_most_permissive_option(self) -> None:
        decision = evaluate_component("dual", "GPL-3.0-only OR MIT", POLICY)
        self.assertEqual(decision.decision, "allow")
        self.assertEqual(decision.reasons, ("MIT: allowlisted",))

    def test_and_picks_most_restrictive_term(self) -> None:
        decision = evaluate_component("combo", "MIT AND (AGPL-3.0-only OR SSPL-1.0)", POLICY)
        self.assertEqual(decision.decision, "deny")
        self.assertEqual(decision.reasons, ("MIT: allowlisted", "AGPL-3.0-only: denylisted"))

    def test_copyleft_review(self) -> None:
        report = evaluate_inventory([{"name": "readline", "license": "GPL-3.0-only"}], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].reasons, ("GPL-3.0-only: copyleft review required",))

    def test_with_exception_entry_overrides_base_license(self) -> None:
        allowed = evaluate_component("jdk", "GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(allowed.decision, "allow")
        other = evaluate_component("lib", "GPL-2.0-only WITH Autoconf-exception-2.0", POLICY)
        self.assertEqual(other.decision, "review")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy.from_lists(allow=["SSPL-1.0"], deny=["SSPL-1.0"])
        self.assertEqual(evaluate_component("db", "SSPL-1.0", policy).decision, "deny")

    def test_unlisted_license_is_denied(self) -> None:
        decision = evaluate_component("odd", "WTFPL", POLICY)
        self.assertEqual(decision.decision, "deny")
        self.assertEqual(decision.reasons, ("WTFPL: not in allowlist",))

    def test_malformed_expression_fails_closed(self) -> None:
        report = evaluate_inventory(
            [{"name": "ok", "license": "MIT"}, {"name": "bad", "license": "MIT XOR GPL-3.0-only"}, {"name": "none"}],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertEqual([d.decision for d in report.decisions], ["allow", "deny", "deny"])
        self.assertIn("unknown operator 'XOR'", report.decisions[1].reasons[0])
        self.assertIn("empty", report.decisions[2].reasons[0])


if __name__ == "__main__":
    unittest.main()
