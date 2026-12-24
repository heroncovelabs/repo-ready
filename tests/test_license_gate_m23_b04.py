import unittest

from repo_ready.license_gate_m23_b04 import (
    ALLOW,
    DENY,
    REVIEW,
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

MIT = LicenseTerm("MIT")
APACHE = LicenseTerm("Apache-2.0")
BSD = LicenseTerm("BSD-3-Clause")

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"}),
)


class TestParsePrecedence(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpression(MIT, AndExpression(APACHE, BSD)),
        )
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 OR BSD-3-Clause"),
            OrExpression(AndExpression(MIT, APACHE), BSD),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            AndExpression(OrExpression(MIT, APACHE), BSD),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR (Apache-2.0)) AND (BSD-3-Clause OR GPL-3.0-only))"),
            AndExpression(OrExpression(MIT, APACHE), OrExpression(BSD, LicenseTerm("GPL-3.0-only"))),
        )

    def test_operators_are_left_associative(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 OR BSD-3-Clause"),
            OrExpression(OrExpression(MIT, APACHE), BSD),
        )

    def test_with_exception_and_special_identifiers(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 OR LicenseRef-acme"),
            OrExpression(LicenseTerm("GPL-2.0-or-later", "Classpath-exception-2.0"), LicenseTerm("LicenseRef-acme")),
        )
        self.assertEqual(parse_expression("GPL-2.0+"), LicenseTerm("GPL-2.0+"))
        self.assertEqual(
            parse_expression("DocumentRef-spdx-tool-1.2:LicenseRef-MIT-Style-2"),
            LicenseTerm("DocumentRef-spdx-tool-1.2:LicenseRef-MIT-Style-2"),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        cases = {
            "": "empty",
            "   ": "empty",
            "MIT AND": "end of expression",
            "OR MIT": "expected a license identifier",
            "(MIT OR Apache-2.0": "missing ')'",
            "MIT)": "unbalanced ')'",
            "()": "expected a license identifier",
            "MIT WITH": "expected an exception identifier",
            "MIT WITH (Classpath-exception-2.0)": "expected an exception identifier",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0": "unexpected 'WITH'",
            "MIT AND AND Apache-2.0": "expected a license identifier",
            "MIT Apache-2.0": "unknown operator 'Apache-2.0'",
            "M!T": "invalid identifier",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError) as context:
                    parse_expression(text)
                self.assertIn(message, str(context.exception))

    def test_unknown_operators_raise(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT & Apache-2.0", "MIT || Apache-2.0"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(text)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(evaluate_expression("MIT", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("gpl-3.0-ONLY", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY).decision, DENY)

    def test_unknown_license_is_denied(self) -> None:
        verdict = evaluate_expression("LicenseRef-mystery", POLICY)
        self.assertEqual(verdict.decision, DENY)
        self.assertEqual(verdict.reasons, ("LicenseRef-mystery is not on the allowlist",))

    def test_or_picks_most_permissive_and_and_most_restrictive(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only AND MIT", POLICY).decision, DENY)
        self.assertEqual(evaluate_expression("GPL-3.0-only AND MIT", POLICY).decision, REVIEW)

    def test_nested_precedence_changes_decision(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR SSPL-1.0 AND Apache-2.0", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("(MIT OR SSPL-1.0) AND GPL-3.0-only", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_expression("(MIT OR GPL-3.0-only) AND (SSPL-1.0 OR Apache-2.0)", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("MIT AND (SSPL-1.0 OR AGPL-3.0-only)", POLICY).decision, DENY)

    def test_with_exception_listed_explicitly(self) -> None:
        verdict = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(verdict.decision, ALLOW)
        self.assertEqual(verdict.reasons, ("GPL-2.0-only WITH Classpath-exception-2.0 is allowlisted",))

    def test_with_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(evaluate_expression("GPL-3.0-only WITH GCC-exception-3.1", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only WITH Classpath-exception-2.0", POLICY).decision, DENY)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"mit"}))
        self.assertEqual(evaluate_expression("MIT", policy).decision, DENY)

    def test_accepts_parsed_expression(self) -> None:
        self.assertEqual(evaluate_expression(OrExpression(MIT, APACHE), POLICY).decision, ALLOW)

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "Apache-2.0"),
                Component("click", "BSD-3-Clause"),
                Component("dual", "GPL-3.0-only OR MIT"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW, ALLOW])
        self.assertEqual(report.decisions[2].reasons, ("MIT is allowlisted",))

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "MIT"),
                Component("readline", "GPL-3.0-only"),
                Component("mongo", "SSPL-1.0 AND MIT"),
                Component("broken", "MIT OR (Apache-2.0"),
                Component("unlabelled", None),
                Component("mystery", "LicenseRef-acme"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        self.assertEqual(
            [(item.name, item.decision) for item in report.decisions],
            [
                ("ok", ALLOW),
                ("readline", REVIEW),
                ("mongo", DENY),
                ("broken", DENY),
                ("unlabelled", DENY),
                ("mystery", DENY),
            ],
        )
        self.assertEqual(report.decisions[1].reasons, ("GPL-3.0-only requires copyleft review",))
        self.assertEqual(report.decisions[2].reasons, ("SSPL-1.0 is denylisted", "MIT is allowlisted"))
        self.assertIn("malformed license expression", report.decisions[3].reasons[0])
        self.assertEqual(report.decisions[4].reasons, ("no license declared",))
        self.assertEqual([item.name for item in report.by_decision(REVIEW)], ["readline"])

    def test_review_only_does_not_pass(self) -> None:
        report = evaluate_inventory([Component("lib", "LGPL-2.1-only")], POLICY)
        self.assertEqual(report.status, REVIEW)
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
