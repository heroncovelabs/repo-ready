import unittest

from repo_ready.license_gate_d25o6b_146 import (
    And,
    ComponentDecision,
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
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only"}),
)


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT "), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 OR BSD-3-Clause"),
            Or((And((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR GPL-2.0-only) AND (Apache-2.0 OR (BSD-3-Clause AND ISC)))")
        self.assertEqual(
            node,
            And(
                (
                    Or((License("MIT"), License("GPL-2.0-only"))),
                    Or((License("Apache-2.0"), And((License("BSD-3-Clause"), License("ISC"))))),
                )
            ),
        )
        self.assertEqual(str(node), "(MIT OR GPL-2.0-only) AND (Apache-2.0 OR (BSD-3-Clause AND ISC))")

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Bison-exception-2.2 OR MIT"),
            Or((License("GPL-2.0-or-later", "Bison-exception-2.2"), License("MIT"))),
        )

    def test_license_ref_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-Custom AND GPL-2.0+ AND DocumentRef-spdx:LicenseRef-x"),
            And((License("LicenseRef-Custom"), License("GPL-2.0+"), License("DocumentRef-spdx:LicenseRef-x"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, expression: str, message: str) -> None:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression(expression)
        self.assertIn(message, str(context.exception))

    def test_malformed_expressions(self) -> None:
        cases = {
            "": "empty expression",
            "   ": "empty expression",
            "MIT AND": "expected license, got end of expression",
            "OR MIT": "expected license, got 'OR'",
            "(MIT OR Apache-2.0": "expected ')'",
            "MIT OR Apache-2.0)": "unexpected ')'",
            "()": "expected license, got ')'",
            "MIT WITH": "expected exception identifier after WITH",
            "MIT WITH (Foo)": "expected exception identifier after WITH",
            "(MIT OR Apache-2.0) WITH Foo": "unexpected 'WITH'",
            "MIT WITH Foo WITH Bar": "unexpected 'WITH'",
            "MIT++": "invalid license identifier 'MIT++'",
        }
        for expression, message in cases.items():
            with self.subTest(expression=expression):
                self.assert_rejected(expression, message)

    def test_unknown_operators(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assert_rejected("MIT and Apache-2.0", "unknown operator 'and'")
        self.assert_rejected("MIT / Apache-2.0", "unexpected character '/'")
        self.assert_rejected("MIT & Apache-2.0", "unexpected character '&'")

    def test_error_reports_position(self) -> None:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression("MIT XOR Apache-2.0")
        self.assertEqual(context.exception.position, 4)
        self.assertIsInstance(context.exception, ValueError)

    def test_evaluate_rejects_malformed_expression(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)


class TestEvaluation(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY), ("allow", ("mit is allowlisted",)))
        self.assertEqual(evaluate_expression("GPL-2.0-only", POLICY)[0], "review")
        self.assertEqual(evaluate_expression("SSPL-1.0", POLICY), ("deny", ("SSPL-1.0 is denylisted",)))
        self.assertEqual(
            evaluate_expression("Unlisted-1.0", POLICY), ("deny", ("Unlisted-1.0 is not covered by the policy",))
        )

    def test_or_picks_most_permissive_and_picks_most_restrictive(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY)[0], "allow")
        self.assertEqual(evaluate_expression("AGPL-3.0-only AND MIT", POLICY)[0], "deny")
        self.assertEqual(evaluate_expression("GPL-2.0-only OR SSPL-1.0", POLICY)[0], "review")

    def test_nested_precedence_changes_decision(self) -> None:
        # AND binds first: MIT OR (SSPL AND Apache) -> MIT is allowed.
        self.assertEqual(evaluate_expression("MIT OR SSPL-1.0 AND Apache-2.0", POLICY)[0], "allow")
        # Parenthesised: (MIT OR SSPL) AND (GPL OR SSPL) -> review.
        decision, reasons = evaluate_expression("(MIT OR SSPL-1.0) AND (GPL-2.0-only OR SSPL-1.0)", POLICY)
        self.assertEqual(decision, "review")
        self.assertEqual(reasons, ("GPL-2.0-only requires copyleft review",))

    def test_and_collects_all_worst_reasons(self) -> None:
        decision, reasons = evaluate_expression("SSPL-1.0 AND MIT AND AGPL-3.0-only", POLICY)
        self.assertEqual(decision, "deny")
        self.assertEqual(reasons, ("SSPL-1.0 is denylisted", "AGPL-3.0-only is denylisted"))

    def test_with_exception_decisions(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY),
            ("allow", ("GPL-2.0-only WITH Classpath-exception-2.0 is allowlisted",)),
        )
        # An exception not named by the policy falls back to the bare license.
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH Bison-exception-2.2", POLICY)[0], "review")
        self.assertEqual(evaluate_expression("MIT WITH Foo-exception", POLICY)[0], "allow")

    def test_exception_cannot_rescue_denied_license(self) -> None:
        policy = LicensePolicy(
            allowlist=frozenset({"AGPL-3.0-only WITH Foo-exception"}), denylist=frozenset({"AGPL-3.0-only"})
        )
        self.assertEqual(evaluate_expression("AGPL-3.0-only WITH Foo-exception", policy)[0], "deny")

    def test_exact_with_term_can_be_denied(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"MIT WITH Bad-exception"}))
        self.assertEqual(evaluate_expression("MIT WITH Bad-exception", policy)[0], "deny")

    def test_accepts_parsed_node(self) -> None:
        self.assertEqual(evaluate_expression(License("Apache-2.0"), POLICY)[0], "allow")


class TestInventoryGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory({"requests": "Apache-2.0", "click": "BSD-3-Clause OR GPL-2.0-only"}, POLICY)
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([item.component for item in report.decisions], ["click", "requests"])

    def test_review_needed(self) -> None:
        report = evaluate_inventory({"lib": "LGPL-2.1-only", "ok": "MIT"}, POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual(report.by_decision("review"), ("lib",))

    def test_denied_and_malformed_components_fail(self) -> None:
        report = evaluate_inventory(
            {"db": "SSPL-1.0", "broken": "MIT XOR Apache-2.0", "copyleft": "GPL-3.0-or-later", "ok": "MIT"},
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)
        self.assertEqual(report.by_decision("deny"), ("broken", "db"))
        self.assertEqual(report.by_decision("review"), ("copyleft",))
        self.assertEqual(report.by_decision("allow"), ("ok",))
        broken = report.decisions[0]
        self.assertEqual(broken.component, "broken")
        self.assertEqual(broken.expression, "MIT XOR Apache-2.0")
        self.assertIn("invalid license expression: unknown operator 'XOR'", broken.reasons[0])
        self.assertEqual(
            report.decisions[1],
            ComponentDecision("copyleft", "GPL-3.0-or-later", "review", ("GPL-3.0-or-later requires copyleft review",)),
        )

    def test_empty_inventory_passes(self) -> None:
        report = evaluate_inventory({}, POLICY)
        self.assertEqual(report.decisions, ())
        self.assertTrue(report.passed)


if __name__ == "__main__":
    unittest.main()
