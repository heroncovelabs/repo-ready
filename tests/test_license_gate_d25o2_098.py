import unittest

from repo_ready.license_gate_d25o2_098 import (
    AndExpression,
    Component,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denylist={"AGPL-3.0-only", "SSPL-1.0"},
    copyleft_review={"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"},
)


class TestParseExpression(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            tree,
            OrExpression(
                (
                    LicenseTerm("MIT"),
                    AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))),
                )
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        tree = parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))")
        self.assertIsInstance(tree, AndExpression)
        self.assertEqual(str(tree), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC AND Zlib))")

    def test_with_exception_and_or_later(self) -> None:
        tree = parse_expression("GPL-2.0+ WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            tree.operands[0], LicenseTerm("GPL-2.0", True, "Classpath-exception-2.0")
        )

    def test_lowercase_operators(self) -> None:
        self.assertEqual(
            parse_expression("mit or apache-2.0"), parse_expression("mit OR apache-2.0")
        )

    def test_syntax_errors(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "MIT && Apache-2.0",
            "MIT++",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operator(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'And'"):
            parse_expression("MIT And Apache-2.0")

    def test_error_reports_position(self) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression("MIT OR $")
        self.assertEqual(caught.exception.position, 7)


class TestEvaluateExpression(unittest.TestCase):
    def test_precedence_affects_result(self) -> None:
        accepted = {"MIT"}
        self.assertTrue(evaluate_expression("MIT OR Apache-2.0 AND GPL-3.0-only", accepted))
        self.assertFalse(evaluate_expression("(MIT OR Apache-2.0) AND GPL-3.0-only", accepted))

    def test_with_exception(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        accepted = {"gpl-2.0-only with classpath-exception-2.0"}
        self.assertTrue(evaluate_expression(expression, accepted))
        self.assertTrue(evaluate_expression(expression, {"GPL-2.0-only"}))
        self.assertFalse(evaluate_expression(expression, {"Classpath-exception-2.0"}))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", {"MIT"})


class TestEvaluateInventory(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [Component("a", "MIT"), Component("b", "Apache-2.0 OR GPL-3.0-only")], POLICY
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual(report.decisions[1].reasons, ("Apache-2.0: allowlisted",))

    def test_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("lib-mit", "mit"),
                Component("lib-gpl", "GPL-3.0-only"),
                Component("lib-agpl", "MIT AND AGPL-3.0-only"),
                Component("lib-unknown", "LicenseRef-Proprietary"),
                Component("lib-broken", "MIT XOR GPL-3.0-only"),
            ],
            POLICY,
        )
        decisions = {d.name: d.decision for d in report.decisions}
        self.assertEqual(
            decisions,
            {
                "lib-mit": "allow",
                "lib-gpl": "review",
                "lib-agpl": "deny",
                "lib-unknown": "deny",
                "lib-broken": "deny",
            },
        )
        reasons = {d.name: d.reasons for d in report.decisions}
        self.assertEqual(reasons["lib-gpl"], ("GPL-3.0-only: copyleft license requires review",))
        self.assertEqual(reasons["lib-agpl"], ("AGPL-3.0-only: denylisted",))
        self.assertEqual(reasons["lib-unknown"], ("LicenseRef-Proprietary: not in allowlist",))
        self.assertIn("unknown operator", reasons["lib-broken"][0])
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)

    def test_review_status_without_denials(self) -> None:
        report = evaluate_inventory(
            [Component("a", "MIT"), Component("b", "(MIT AND LGPL-2.1-only) OR SSPL-1.0")], POLICY
        )
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)

    def test_with_exception_entry_overrides_base_license(self) -> None:
        report = evaluate_inventory(
            [
                Component("jdk", "GPL-2.0-only WITH Classpath-exception-2.0"),
                Component("other", "GPL-2.0-only WITH Autoconf-exception-2.0"),
            ],
            POLICY,
        )
        self.assertEqual([d.decision for d in report.decisions], ["allow", "review"])

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist={"MIT"}, denylist={"mit"})
        report = evaluate_inventory([Component("a", "MIT")], policy)
        self.assertEqual(report.decisions[0].decision, "deny")


if __name__ == "__main__":
    unittest.main()
