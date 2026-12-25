import unittest

from repo_ready.license_gate_d25o5_185 import (
    ALLOW,
    DENY,
    REVIEW,
    Compound,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only"}),
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Compound("OR", (LicenseTerm("MIT"), Compound("AND", (LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))")
        self.assertEqual(node.operator, "AND")
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC AND Zlib))")

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(node.operands[0], LicenseTerm("GPL-2.0-or-later", "Classpath-exception-2.0"))

    def test_license_ref_and_plus(self) -> None:
        node = parse_expression("LicenseRef-acme AND GPL-2.0+ AND DocumentRef-x:LicenseRef-y")
        self.assertEqual([op.license_id for op in node.operands], ["LicenseRef-acme", "GPL-2.0+", "DocumentRef-x:LicenseRef-y"])

    def test_syntax_errors(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT OR OR Apache-2.0",
            "(MIT",
            "MIT)",
            "()",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "MIT & Apache-2.0",
            "MIT Apache-2.0",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operator(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT and Apache-2.0")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def evaluate(self, text: str) -> str:
        return evaluate_expression(parse_expression(text), POLICY.classify)

    def test_or_picks_best_and_picks_worst(self) -> None:
        self.assertEqual(self.evaluate("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(self.evaluate("AGPL-3.0-only AND MIT"), DENY)
        self.assertEqual(self.evaluate("GPL-2.0-only AND MIT"), REVIEW)

    def test_nested_precedence(self) -> None:
        self.assertEqual(self.evaluate("MIT OR SSPL-1.0 AND Apache-2.0"), ALLOW)
        self.assertEqual(self.evaluate("(MIT OR SSPL-1.0) AND AGPL-3.0-only"), DENY)
        self.assertEqual(self.evaluate("(MIT OR (SSPL-1.0 AND Apache-2.0)) AND (LGPL-2.1-only OR SSPL-1.0)"), REVIEW)

    def test_with_exception_lookup(self) -> None:
        self.assertEqual(self.evaluate("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(self.evaluate("GPL-2.0-only WITH LLVM-exception"), REVIEW)
        self.assertEqual(self.evaluate("AGPL-3.0-only WITH Classpath-exception-2.0"), DENY)

    def test_matching_ignores_case_and_unknown_is_denied(self) -> None:
        self.assertEqual(self.evaluate("mit"), ALLOW)
        self.assertEqual(self.evaluate("WTFPL"), DENY)


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "dual", "license": "MIT OR GPL-3.0-only"},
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
                {"name": "bad", "license": "SSPL-1.0 AND MIT"},
                {"name": "broken", "license": "MIT XOR"},
                {"name": "missing"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        by_name = {d.name: d for d in report.decisions}
        self.assertEqual(by_name["ok"].decision, ALLOW)
        self.assertEqual(by_name["copyleft"].decision, REVIEW)
        self.assertEqual(by_name["bad"].decision, DENY)
        self.assertEqual(by_name["bad"].terms, (("SSPL-1.0", DENY), ("MIT", ALLOW)))
        self.assertIn("SSPL-1.0=deny", by_name["bad"].reason)
        self.assertEqual(by_name["broken"].decision, DENY)
        self.assertIn("malformed license expression", by_name["broken"].reason)
        self.assertEqual(by_name["missing"].decision, DENY)
        self.assertEqual(by_name["missing"].reason, "missing license expression")

    def test_review_blocks_gate(self) -> None:
        report = evaluate_inventory([{"name": "gpl", "license": "GPL-2.0-only"}], POLICY)
        self.assertEqual(report.status, REVIEW)
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_policy_rejects_malformed_entries(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            LicensePolicy(allowlist=frozenset({"MIT OR"}))


if __name__ == "__main__":
    unittest.main()
