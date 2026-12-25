import unittest

from repo_ready.license_gate_d25o2_022 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    Component,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    Or,
    evaluate_gate,
    parse_expression,
    satisfies,
)

MIT = LicenseTerm("MIT")
APACHE = LicenseTerm("Apache-2.0")
BSD = LicenseTerm("BSD-3-Clause")

POLICY = LicensePolicy(
    allowed=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denied=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-or-later"}),
)


class TestParsePrecedence(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"), Or(MIT, And(APACHE, BSD)))
        self.assertEqual(parse_expression("MIT AND Apache-2.0 OR BSD-3-Clause"), Or(And(MIT, APACHE), BSD))

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"), And(Or(MIT, APACHE), BSD))

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR (Apache-2.0)) AND (BSD-3-Clause OR MIT))"),
            And(Or(MIT, APACHE), Or(BSD, MIT)),
        )

    def test_operators_are_left_associative(self) -> None:
        self.assertEqual(parse_expression("MIT OR Apache-2.0 OR BSD-3-Clause"), Or(Or(MIT, APACHE), BSD))

    def test_or_later_and_license_refs(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), LicenseTerm("GPL-2.0", or_later=True))
        self.assertEqual(
            parse_expression("DocumentRef-spdx:LicenseRef-custom"),
            LicenseTerm("DocumentRef-spdx:LicenseRef-custom"),
        )

    def test_nested_precedence_evaluation(self) -> None:
        self.assertTrue(satisfies("MIT OR Apache-2.0 AND GPL-3.0-only", {"MIT"}))
        self.assertFalse(satisfies("(MIT OR Apache-2.0) AND GPL-3.0-only", {"MIT"}))
        self.assertTrue(satisfies("(MIT OR Apache-2.0) AND (GPL-3.0-only OR BSD-3-Clause)", {"apache-2.0", "bsd-3-clause"}))


class TestWithExceptions(unittest.TestCase):
    def test_with_attaches_exception_to_term(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Bison-exception-2.2 OR MIT"),
            Or(LicenseTerm("GPL-2.0-or-later", exception="Bison-exception-2.2"), MIT),
        )

    def test_with_binds_tighter_than_and(self) -> None:
        term = LicenseTerm("GPL-2.0-only", exception="Classpath-exception-2.0")
        self.assertEqual(parse_expression("MIT AND GPL-2.0-only WITH Classpath-exception-2.0"), And(MIT, term))
        self.assertEqual(str(term), "GPL-2.0-only WITH Classpath-exception-2.0")

    def test_exception_term_matches_whole_then_bare_license(self) -> None:
        self.assertEqual(POLICY.judge(parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")), ALLOW)
        self.assertEqual(POLICY.judge(parse_expression("GPL-2.0-only WITH Autoconf-exception-2.0")), REVIEW)
        self.assertTrue(satisfies("Apache-2.0 WITH LLVM-exception", {"Apache-2.0"}))


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for expression in [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT OR OR Apache-2.0",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH AND",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT/Apache-2.0",
            "MIT, Apache-2.0",
        ]:
            with self.subTest(expression=expression), self.assertRaises(LicenseExpressionError):
                parse_expression(expression)

    def test_unknown_or_lowercase_operators_raise(self) -> None:
        for expression in ["MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT Apache-2.0"]:
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(expression)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestPolicyGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_gate(
            [Component("requests", "Apache-2.0"), {"name": "click", "license": "BSD-3-Clause OR GPL-2.0-only"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])
        self.assertEqual(report.decisions[1].reason, "allowed by: BSD-3-Clause")

    def test_denylisted_component_fails(self) -> None:
        report = evaluate_gate([Component("mongo", "MIT AND SSPL-1.0"), Component("ok", "MIT")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertEqual([d.component for d in report.denied], ["mongo"])
        self.assertIn("SSPL-1.0", report.denied[0].reason)

    def test_unlisted_license_is_denied(self) -> None:
        decision = evaluate_gate([Component("weird", "WTFPL")], POLICY).decisions[0]
        self.assertEqual(decision.decision, DENY)

    def test_copyleft_requires_review(self) -> None:
        report = evaluate_gate([Component("readline", "MIT AND LGPL-2.1-or-later")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")
        self.assertEqual(report.needs_review[0].reason, "copyleft review required for: LGPL-2.1-or-later")

    def test_denylist_overrides_allowlist(self) -> None:
        policy = LicensePolicy(allowed=frozenset({"MIT"}), denied=frozenset({"mit"}))
        self.assertEqual(evaluate_gate([Component("x", "MIT")], policy).decisions[0].decision, DENY)

    def test_malformed_expression_fails_closed(self) -> None:
        report = evaluate_gate([Component("bad", "MIT XOR Apache-2.0"), {"name": "missing"}], POLICY)
        self.assertEqual(report.status, "fail")
        self.assertEqual([d.decision for d in report.decisions], [DENY, DENY])
        self.assertTrue(report.decisions[0].reason.startswith("invalid license expression: unknown operator"))


if __name__ == "__main__":
    unittest.main()
