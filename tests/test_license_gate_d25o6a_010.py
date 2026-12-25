import unittest

from repo_ready.license_gate_d25o6a_010 import (
    ALLOW,
    DENY,
    REVIEW,
    Conjunction,
    Disjunction,
    License,
    LicenseExpressionError,
    LicensePolicy,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denylist={"AGPL-3.0-only", "GPL-2.0-only"},
    copyleft_review={"LGPL-2.1-only", "MPL-2.0"},
)


class ParseTest(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Disjunction((License("MIT"), Conjunction((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (MPL-2.0)))"),
            Conjunction(
                (
                    Disjunction((License("MIT"), License("Apache-2.0"))),
                    Disjunction((License("BSD-3-Clause"), License("MPL-2.0"))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            Disjunction((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )
        self.assertEqual(str(node.operands[0]), "GPL-2.0-only WITH Classpath-exception-2.0")

    def test_lowercase_operators_and_license_refs(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ or LicenseRef-custom"),
            Disjunction((License("GPL-2.0+"), License("LicenseRef-custom"))),
        )


class SyntaxErrorTest(unittest.TestCase):
    def assertRejected(self, text: object, message: str) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, message):
            parse_expression(text)

    def test_unknown_operator(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")

    def test_mixed_case_operator_is_unknown(self) -> None:
        self.assertRejected("MIT And Apache-2.0", "unknown operator 'And'")

    def test_invalid_characters(self) -> None:
        self.assertRejected("MIT & Apache-2.0", "unexpected character '&'")

    def test_unbalanced_parentheses(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0", "missing closing parenthesis")
        self.assertRejected("MIT OR Apache-2.0)", r"unexpected '\)'")

    def test_dangling_operators(self) -> None:
        self.assertRejected("MIT AND", "unexpected end")
        self.assertRejected("OR MIT", "unexpected 'OR'")
        self.assertRejected("MIT WITH", "unexpected end")
        self.assertRejected("MIT AND OR Apache-2.0", "unexpected 'OR'")

    def test_with_requires_simple_license(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0) WITH Foo-exception", "unexpected 'WITH'")
        self.assertRejected("MIT WITH (Foo)", r"unexpected '\('")

    def test_empty_and_non_string(self) -> None:
        self.assertRejected("   ", "empty")
        self.assertRejected("()", r"unexpected '\)'")
        self.assertRejected(None, "must be a string")


class EvaluateTest(unittest.TestCase):
    def test_single_term_decisions(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("MPL-2.0", POLICY), REVIEW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY), DENY)

    def test_unlisted_license_fails_closed(self) -> None:
        self.assertEqual(evaluate_expression("WTFPL", POLICY), DENY)

    def test_or_picks_most_permissive_and_and_most_restrictive(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("MIT AND MPL-2.0", POLICY), REVIEW)
        self.assertEqual(evaluate_expression("MIT AND AGPL-3.0-only", POLICY), DENY)

    def test_nested_precedence_changes_result(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR AGPL-3.0-only AND MPL-2.0", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("(MIT OR AGPL-3.0-only) AND MPL-2.0", POLICY), REVIEW)
        self.assertEqual(
            evaluate_expression("((MIT AND (AGPL-3.0-only OR BSD-3-Clause)) OR GPL-2.0-only)", POLICY),
            ALLOW,
        )

    def test_with_exception_uses_full_term_before_base_license(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only", POLICY), DENY)
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY), ALLOW
        )
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH Other-exception", POLICY), DENY)
        self.assertEqual(evaluate_expression("MPL-2.0 WITH Other-exception", POLICY), REVIEW)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist={"MIT"}, denylist={"MIT"})
        self.assertEqual(evaluate_expression("MIT", policy), DENY)

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT NOT Apache-2.0", POLICY)


class InventoryTest(unittest.TestCase):
    def test_gate_passes_when_all_components_allowed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.32.0", "license": "Apache-2.0"},
                {"name": "attrs", "version": "23.1.0", "license": "MIT OR AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([c.decision for c in report.components], [ALLOW, ALLOW])

    def test_gate_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "weak", "version": "1.0", "license": "LGPL-2.1-only"},
                {"name": "strong", "version": "1.0", "license": "AGPL-3.0-only"},
                {"name": "broken", "version": "1.0", "license": "MIT XOR BSD-3-Clause"},
                {"name": "missing", "version": "1.0"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        decisions = {c.name: c.decision for c in report.components}
        self.assertEqual(
            decisions,
            {"ok": ALLOW, "weak": REVIEW, "strong": DENY, "broken": DENY, "missing": DENY},
        )
        self.assertEqual([c.name for c in report.by_decision(REVIEW)], ["weak"])
        broken = report.components[3]
        self.assertIn("unknown operator 'XOR'", broken.reason)
        self.assertEqual(broken.expression, "MIT XOR BSD-3-Clause")
        self.assertIn("must be a string", report.components[4].reason)

    def test_review_alone_blocks_gate(self) -> None:
        report = evaluate_inventory([{"name": "mpl", "version": "2", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.components[0].reason, "copyleft license requires review")


if __name__ == "__main__":
    unittest.main()
