import unittest

from repo_ready.license_gate_d26o8a_158 import (
    AllOf,
    AnyOf,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "GPL-2.0-only"}),
    copyleft_review=frozenset({"LGPL-2.1-only", "MPL-2.0"}),
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            AnyOf((LicenseTerm("MIT"), AllOf((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR MPL-2.0))"),
            AllOf(
                (
                    AnyOf((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    AnyOf((LicenseTerm("BSD-3-Clause"), LicenseTerm("MPL-2.0"))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            AnyOf((LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT"))),
        )

    def test_license_ref_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-Custom AND GPL-2.0+"),
            AllOf((LicenseTerm("LicenseRef-Custom"), LicenseTerm("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, expression: str, message: str) -> None:
        with self.assertRaises(LicenseExpressionError) as ctx:
            parse_expression(expression)
        self.assertIn(message, str(ctx.exception))

    def test_empty(self) -> None:
        self.assertRejected("   ", "empty license expression")

    def test_unknown_operators(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assertRejected("MIT and Apache-2.0", "unknown operator 'and'")
        self.assertRejected("(MIT NOT Apache-2.0)", "unknown operator 'NOT'")

    def test_invalid_character(self) -> None:
        self.assertRejected("MIT & Apache-2.0", "unexpected character '&'")

    def test_unbalanced_parentheses(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0", "unexpected end of expression")
        self.assertRejected("MIT OR Apache-2.0)", "unexpected ')'")

    def test_dangling_operators(self) -> None:
        self.assertRejected("MIT AND", "unexpected end of expression")
        self.assertRejected("OR MIT", "unexpected 'OR'")
        self.assertRejected("MIT AND OR Apache-2.0", "unexpected 'OR'")
        self.assertRejected("()", "unexpected ')'")

    def test_with_requires_simple_license_and_exception(self) -> None:
        self.assertRejected("MIT WITH", "unexpected end of expression")
        self.assertRejected("MIT WITH (Foo)", "unexpected '('")
        self.assertRejected("(MIT OR BSD-3-Clause) WITH Foo", "unexpected 'WITH'")

    def test_error_records_position(self) -> None:
        with self.assertRaises(LicenseExpressionError) as ctx:
            parse_expression("MIT XOR Apache-2.0")
        self.assertEqual(ctx.exception.position, 4)
        self.assertIsInstance(ctx.exception, ValueError)


class TestEvaluateExpression(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(evaluate_expression("MIT", POLICY).decision, "allow")
        self.assertEqual(evaluate_expression("mit", POLICY).decision, "allow")
        self.assertEqual(evaluate_expression("MPL-2.0", POLICY).decision, "review")
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY).decision, "deny")

    def test_unlisted_license_fails_closed(self) -> None:
        result = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(result.decision, "deny")
        self.assertEqual(result.reasons, ("WTFPL is not allowlisted",))

    def test_or_picks_least_restrictive(self) -> None:
        result = evaluate_expression("AGPL-3.0-only OR MIT", POLICY)
        self.assertEqual(result.decision, "allow")
        self.assertEqual(result.reasons, ("MIT is allowlisted",))

    def test_and_picks_most_restrictive(self) -> None:
        result = evaluate_expression("MIT AND MPL-2.0", POLICY)
        self.assertEqual(result.decision, "review")
        self.assertEqual(result.reasons, ("MPL-2.0 requires copyleft review",))

    def test_precedence_changes_outcome(self) -> None:
        # Without parentheses this reads (AGPL AND MIT) OR Apache.
        self.assertEqual(evaluate_expression("AGPL-3.0-only AND MIT OR Apache-2.0", POLICY).decision, "allow")
        self.assertEqual(evaluate_expression("AGPL-3.0-only AND (MIT OR Apache-2.0)", POLICY).decision, "deny")

    def test_nested_expression(self) -> None:
        expression = "(MIT OR (AGPL-3.0-only AND Apache-2.0)) AND (LGPL-2.1-only OR WTFPL)"
        self.assertEqual(evaluate_expression(expression, POLICY).decision, "review")

    def test_with_exception_matches_specific_entry(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only", POLICY).decision, "deny")
        result = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(result.decision, "allow")
        self.assertEqual(result.reasons, ("GPL-2.0-only WITH Classpath-exception-2.0 is allowlisted",))

    def test_with_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(evaluate_expression("MPL-2.0 WITH Some-exception", POLICY).decision, "review")
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH Other-exception", POLICY).decision, "deny")

    def test_denylist_takes_precedence(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"mit"}))
        self.assertEqual(evaluate_expression("MIT", policy).decision, "deny")

    def test_accepts_parsed_tree(self) -> None:
        tree = parse_expression("MIT OR WTFPL")
        self.assertEqual(evaluate_expression(tree, POLICY).decision, "allow")

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)


class TestEvaluateInventory(unittest.TestCase):
    def test_gate_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.32.0", "license": "Apache-2.0"},
                {"name": "chardet", "version": "5.2.0", "license": "LGPL-2.1-only"},
                {"name": "dual", "version": "1.0", "license": "MIT OR AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.denied, ())
        self.assertEqual(report.review_required, ("chardet",))
        self.assertEqual(report.summary(), {"allow": 2, "review": 1, "deny": 0})
        self.assertEqual([d.decision for d in report.decisions], ["allow", "review", "allow"])

    def test_gate_fails(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "agpl", "version": "2.0", "license": "AGPL-3.0-only AND MIT"},
                {"name": "broken", "version": "0.1", "license": "MIT XOR Apache-2.0"},
                {"name": "unlicensed", "version": "0.2"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.denied, ("agpl", "broken", "unlicensed"))
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["agpl"].reasons, ("AGPL-3.0-only is denylisted",))
        self.assertEqual(decisions["agpl"].version, "2.0")
        self.assertIn("unknown operator 'XOR'", decisions["broken"].reasons[0])
        self.assertTrue(decisions["broken"].reasons[0].startswith("malformed license expression"))
        self.assertEqual(decisions["unlicensed"].reasons, ("missing license expression",))

    def test_empty_inventory_passes(self) -> None:
        report = evaluate_inventory([], POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(report.summary(), {"allow": 0, "review": 0, "deny": 0})


if __name__ == "__main__":
    unittest.main()
