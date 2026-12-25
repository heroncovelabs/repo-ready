import unittest

from repo_ready.license_gate_d25o4_134 import (
    AndExpression,
    Component,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate_expression,
    evaluate_gate,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only"}),
)


def decide(text: str) -> str:
    return evaluate_expression(parse_expression(text), POLICY)[0]


class TestParser(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpression((LicenseTerm("MIT"), AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))"),
            AndExpression(
                (
                    OrExpression((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    OrExpression((LicenseTerm("BSD-3-Clause"), LicenseTerm("ISC"))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            OrExpression((LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT"))),
        )

    def test_lowercase_operators_and_special_identifiers(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ and LicenseRef-acme"),
            AndExpression((LicenseTerm("GPL-2.0+"), LicenseTerm("LicenseRef-acme"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, text: str, message: str) -> None:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression(text)
        self.assertIn(message, str(context.exception))

    def test_malformed_expressions(self) -> None:
        cases = {
            "": "empty",
            "   ": "empty",
            "MIT AND": "expected license identifier",
            "OR MIT": "expected license identifier",
            "(MIT OR Apache-2.0": "expected ')'",
            "MIT)": "unexpected ')'",
            "()": "expected license identifier",
            "MIT WITH": "expected exception identifier",
            "(MIT) WITH Classpath-exception-2.0": "unexpected 'WITH'",
            "MIT & Apache-2.0": "unexpected character '&'",
            "MIT AND AND Apache-2.0": "expected license identifier",
            "-MIT": "invalid license identifier",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                self.assert_rejected(text, message)

    def test_unknown_operators(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assert_rejected("(MIT Or Apache-2.0)", "unknown operator 'Or'")

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluation(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(decide("mit"), "allow")
        self.assertEqual(decide("GPL-3.0-or-later"), "review")
        self.assertEqual(decide("AGPL-3.0-only"), "deny")
        self.assertEqual(decide("WTFPL"), "deny")

    def test_and_or_precedence(self) -> None:
        # MIT OR (AGPL AND Apache) -> allow via MIT; (MIT OR AGPL) AND SSPL -> deny.
        self.assertEqual(decide("MIT OR AGPL-3.0-only AND Apache-2.0"), "allow")
        self.assertEqual(decide("(MIT OR AGPL-3.0-only) AND SSPL-1.0"), "deny")
        self.assertEqual(decide("MIT AND (GPL-2.0-only OR AGPL-3.0-only)"), "review")

    def test_with_exception_decisions(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(decide("GPL-2.0-only WITH Autoconf-exception-2.0"), "review")
        self.assertEqual(decide("AGPL-3.0-only WITH Classpath-exception-2.0"), "deny")

    def test_exception_term_can_be_denylisted(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"MIT WITH Foo-exception"}))
        self.assertEqual(evaluate_expression(parse_expression("MIT WITH Foo-exception"), policy)[0], "deny")


class TestGate(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_gate(
            [Component("requests", "2.31.0", "Apache-2.0"), Component("click", "8.1.0", "BSD-3-Clause OR MIT")],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "allow")
        self.assertEqual([item.decision for item in report.decisions], ["allow", "allow"])

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_gate(
            [
                Component("ok", "1.0", "MIT"),
                Component("copyleft", "1.0", "LGPL-2.1-only"),
                Component("banned", "1.0", "MIT AND SSPL-1.0"),
                Component("broken", "1.0", "MIT XOR Apache-2.0"),
                Component("unlicensed", "1.0", None),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "deny")
        decisions = {item.component.name: item for item in report.decisions}
        self.assertEqual(decisions["ok"].decision, "allow")
        self.assertEqual(decisions["copyleft"].decision, "review")
        self.assertIn("requires review", decisions["copyleft"].reason)
        self.assertEqual(decisions["banned"].decision, "deny")
        self.assertIn("SSPL-1.0 is denylisted", decisions["banned"].reason)
        self.assertEqual(decisions["broken"].decision, "deny")
        self.assertIn("malformed license expression", decisions["broken"].reason)
        self.assertEqual(decisions["unlicensed"].decision, "deny")
        self.assertEqual([item.component.name for item in report.by_decision("deny")], ["banned", "broken", "unlicensed"])

    def test_review_only_does_not_pass(self) -> None:
        report = evaluate_gate([Component("gpl", "1.0", "GPL-2.0-only")], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_gate([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
