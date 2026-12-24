import unittest

from repo_ready.license_gate_m23_b04 import (
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denylist={"AGPL-3.0-only", "SSPL-1.0"},
    copyleft_review={"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"},
)


class TestParse(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )
        self.assertEqual(str(node), "MIT OR Apache-2.0 AND BSD-3-Clause")

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))")
        self.assertEqual(
            node,
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), License("ISC"))),
                )
            ),
        )
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-or-later WITH Bison-exception-2.2 OR MIT")
        self.assertEqual(
            node, Or((License("GPL-2.0-or-later", "Bison-exception-2.2"), License("MIT")))
        )

    def test_license_refs_and_plus(self) -> None:
        node = parse_expression("DocumentRef-spdx:LicenseRef-custom AND GPL-2.0+")
        self.assertEqual(
            node, And((License("DocumentRef-spdx:LicenseRef-custom"), License("GPL-2.0+")))
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for expression in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operators_raise(self) -> None:
        for expression in ("MIT and Apache-2.0", "MIT & Apache-2.0", "MIT / BSD-3-Clause", "MIT, ISC"):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_error_reports_position(self) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression("MIT or ISC")
        self.assertEqual(caught.exception.position, 4)
        self.assertIsInstance(caught.exception, ValueError)


class TestEvaluateExpression(unittest.TestCase):
    def test_or_and_precedence(self) -> None:
        expression = "MIT OR Apache-2.0 AND BSD-3-Clause"
        self.assertTrue(evaluate_expression(expression, {"MIT"}))
        self.assertFalse(evaluate_expression(expression, {"Apache-2.0"}))
        self.assertTrue(evaluate_expression(expression, {"apache-2.0", "bsd-3-clause"}))
        self.assertFalse(evaluate_expression("(MIT OR Apache-2.0) AND BSD-3-Clause", {"MIT"}))

    def test_with_exception(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(evaluate_expression(expression, {"GPL-2.0-only WITH Classpath-exception-2.0"}))
        self.assertTrue(evaluate_expression(expression, {"GPL-2.0-only"}))
        self.assertFalse(evaluate_expression(expression, {"Classpath-exception-2.0"}))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", {"MIT"})


class TestInventoryGate(unittest.TestCase):
    def test_all_allowlisted_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1.0", "license": "MIT"},
                {"name": "b", "version": "2.0", "license": "Apache-2.0 AND (BSD-3-Clause OR GPL-3.0-only)"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([item.decision for item in report.decisions], ["allow", "allow"])
        self.assertEqual(report.decisions[1].reasons, ("Apache-2.0: allowlisted", "BSD-3-Clause: allowlisted"))

    def test_denylisted_component_fails(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "bad", "license": "MIT AND agpl-3.0-only"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        (denied,) = report.by_decision("deny")
        self.assertEqual(denied.name, "bad")
        self.assertIn("agpl-3.0-only: denylisted", denied.reasons)

    def test_copyleft_requires_review(self) -> None:
        report = evaluate_inventory([{"name": "gpl", "license": "GPL-3.0-only OR SSPL-1.0"}], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].reasons, ("GPL-3.0-only: copyleft license requires review",))

    def test_allowlisted_with_exception_overrides_review(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "jdk", "license": "GPL-2.0-only WITH Classpath-exception-2.0"},
                {"name": "other", "license": "GPL-2.0-only WITH Bison-exception-2.2"},
            ],
            POLICY,
        )
        self.assertEqual([item.decision for item in report.decisions], ["allow", "review"])

    def test_unknown_license_is_denied(self) -> None:
        report = evaluate_inventory([{"name": "x", "license": "LicenseRef-proprietary"}], POLICY)
        self.assertEqual(report.decisions[0].decision, "deny")
        self.assertEqual(report.decisions[0].reasons, ("LicenseRef-proprietary: not on allowlist",))

    def test_malformed_or_missing_expression_fails_closed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "broken", "license": "MIT OR (Apache-2.0"},
                {"name": "lowercase", "license": "MIT or Apache-2.0"},
                {"name": "missing"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertEqual([item.decision for item in report.decisions], ["deny", "deny", "deny"])
        self.assertTrue(report.decisions[0].reasons[0].startswith("malformed expression"))
        self.assertEqual(report.decisions[2].reasons, ("missing license expression",))

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
