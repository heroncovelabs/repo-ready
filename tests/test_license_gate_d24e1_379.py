from __future__ import annotations

import unittest

from repo_ready.license_gate_d24e1_379 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    Component,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate,
    evaluate_component,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-or-later"}),
)


class TestParseExpression(unittest.TestCase):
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
        expression = parse_expression("((MIT AND (ISC OR Zlib)) OR GPL-2.0-only)")
        self.assertEqual(
            expression,
            Or((And((License("MIT"), Or((License("ISC"), License("Zlib"))))), License("GPL-2.0-only"))),
        )
        self.assertEqual(str(expression), "MIT AND (ISC OR Zlib) OR GPL-2.0-only")

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_lowercase_operators_and_plus_suffix(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ with Bison-exception-2.2 and MIT"),
            And((License("GPL-2.0+", "Bison-exception-2.2"), License("MIT"))),
        )

    def test_malformed_expressions_raise(self) -> None:
        cases = {
            "": "empty",
            "   ": "empty",
            "MIT AND": "unexpected end",
            "OR MIT": "expected license identifier",
            "(MIT OR Apache-2.0": "unexpected end",
            "MIT OR Apache-2.0)": "unbalanced",
            "()": "expected license identifier",
            "MIT WITH": "unexpected end",
            "MIT WITH (Classpath-exception-2.0)": "expected exception identifier",
            "(MIT OR ISC) WITH Classpath-exception-2.0": "unknown operator 'WITH'",
            "MIT & Apache-2.0": "unexpected character '&'",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, message):
                    parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT Apache-2.0", "MIT And Apache-2.0"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(text)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluate(unittest.TestCase):
    def test_or_takes_most_lenient_option(self) -> None:
        decision, reasons = evaluate(parse_expression("AGPL-3.0-only OR MIT"), POLICY)
        self.assertEqual(decision, ALLOW)
        self.assertEqual(reasons, ("MIT is allowlisted",))

    def test_and_takes_strictest_operand(self) -> None:
        decision, reasons = evaluate(parse_expression("MIT AND GPL-2.0-only"), POLICY)
        self.assertEqual(decision, REVIEW)
        self.assertEqual(reasons, ("MIT is allowlisted", "GPL-2.0-only requires copyleft review"))

    def test_precedence_changes_decision(self) -> None:
        self.assertEqual(evaluate(parse_expression("MIT OR SSPL-1.0 AND Apache-2.0"), POLICY)[0], ALLOW)
        self.assertEqual(evaluate(parse_expression("(MIT OR SSPL-1.0) AND AGPL-3.0-only"), POLICY)[0], DENY)

    def test_with_exception_matches_full_term_first(self) -> None:
        self.assertEqual(
            evaluate(parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"), POLICY)[0], ALLOW
        )

    def test_with_exception_falls_back_to_base_license(self) -> None:
        decision, reasons = evaluate(parse_expression("GPL-2.0-only WITH Bison-exception-2.2"), POLICY)
        self.assertEqual(decision, REVIEW)
        self.assertEqual(reasons, ("GPL-2.0-only WITH Bison-exception-2.2 requires copyleft review",))

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(evaluate(parse_expression("mit"), POLICY)[0], ALLOW)

    def test_unlisted_license_is_denied(self) -> None:
        decision, reasons = evaluate(parse_expression("WTFPL"), POLICY)
        self.assertEqual(decision, DENY)
        self.assertEqual(reasons, ("WTFPL is not allowlisted",))

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"MIT"}))
        self.assertEqual(evaluate(License("MIT"), policy)[0], DENY)


class TestPolicyGate(unittest.TestCase):
    def test_inventory_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [Component("requests", "Apache-2.0"), Component("click", "BSD-3-Clause OR GPL-2.0-only")],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW])

    def test_inventory_needs_review_for_copyleft(self) -> None:
        report = evaluate_inventory(
            [Component("requests", "Apache-2.0"), Component("chardet", "LGPL-2.1-or-later")],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, REVIEW)
        self.assertEqual(report.decisions[1].reasons, ("LGPL-2.1-or-later requires copyleft review",))

    def test_inventory_fails_on_denied_component(self) -> None:
        report = evaluate_inventory(
            [
                Component("chardet", "LGPL-2.1-or-later"),
                Component("mongo-thing", "SSPL-1.0 AND MIT"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        decisions = {item.name: item.decision for item in report.decisions}
        self.assertEqual(decisions, {"chardet": REVIEW, "mongo-thing": DENY})

    def test_malformed_component_expression_fails_closed(self) -> None:
        decision = evaluate_component(Component("weird", "MIT XOR Apache-2.0"), POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reasons, ("invalid license expression: unknown operator 'XOR'",))

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
