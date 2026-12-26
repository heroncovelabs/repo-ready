import unittest

from repo_ready.license_gate_d26o8b_110 import (
    ALLOW,
    DENY,
    REVIEW,
    Conjunction,
    Disjunction,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    evaluate_component,
    evaluate_expression,
    evaluate_gate,
    parse_expression,
)

POLICY = LicensePolicy.from_lists(
    allowlist=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denylist=["AGPL-3.0-only", "SSPL-1.0"],
    copyleft_review=["GPL-2.0-only", "LGPL-2.1-only", "MPL-2.0"],
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            tree,
            Disjunction(
                (
                    LicenseTerm("MIT"),
                    Conjunction((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))),
                )
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        tree = parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))")
        self.assertEqual(
            str(tree), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC AND Zlib))"
        )

    def test_with_exception(self) -> None:
        tree = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            tree,
            Disjunction(
                (LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT"))
            ),
        )

    def test_license_refs_and_or_later(self) -> None:
        tree = parse_expression("GPL-2.0+ OR DocumentRef-x:LicenseRef-custom")
        self.assertEqual(
            tree.operands, (LicenseTerm("GPL-2.0+"), LicenseTerm("DocumentRef-x:LicenseRef-custom"))
        )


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
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
        ]:
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operators_raise(self) -> None:
        for expression in ["MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT or Apache-2.0"]:
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(expression)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_precedence_affects_result(self) -> None:
        accepted = ["MIT"]
        self.assertTrue(evaluate_expression("MIT OR GPL-3.0-only AND Apache-2.0", accepted))
        self.assertFalse(evaluate_expression("(MIT OR GPL-3.0-only) AND Apache-2.0", accepted))

    def test_with_exception_matching(self) -> None:
        exact = ["GPL-2.0-only WITH Classpath-exception-2.0"]
        self.assertTrue(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", exact))
        self.assertFalse(evaluate_expression("GPL-2.0-only", exact))
        self.assertTrue(evaluate_expression("gpl-2.0-only WITH Classpath-exception-2.0", ["GPL-2.0-only"]))

    def test_malformed_expression_fails_closed(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", ["MIT"])


class TestPolicyGate(unittest.TestCase):
    def test_allowlisted_component(self) -> None:
        decision = evaluate_component("requests", "Apache-2.0", POLICY)
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.licenses, ("Apache-2.0",))

    def test_or_picks_best_option(self) -> None:
        decision = evaluate_component("lib", "AGPL-3.0-only OR (MIT AND BSD-3-Clause)", POLICY)
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.licenses, ("MIT", "BSD-3-Clause"))

    def test_and_takes_worst_option(self) -> None:
        decision = evaluate_component("lib", "MIT AND AGPL-3.0-only", POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertIn("denylisted: AGPL-3.0-only", decision.reason)

    def test_copyleft_requires_review(self) -> None:
        decision = evaluate_component("lib", "MIT AND (LGPL-2.1-only OR AGPL-3.0-only)", POLICY)
        self.assertEqual(decision.decision, REVIEW)
        self.assertIn("LGPL-2.1-only", decision.reason)

    def test_with_exception_entry_beats_bare_review_entry(self) -> None:
        with_exception = evaluate_component(
            "jdk", "GPL-2.0-only WITH Classpath-exception-2.0", POLICY
        )
        self.assertEqual(with_exception.decision, ALLOW)
        self.assertEqual(evaluate_component("jdk", "GPL-2.0-only", POLICY).decision, REVIEW)

    def test_unknown_license_is_denied(self) -> None:
        decision = evaluate_component("lib", "WTFPL", POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertIn("not on allowlist", decision.reason)

    def test_denylist_takes_precedence(self) -> None:
        policy = LicensePolicy.from_lists(allowlist=["SSPL-1.0"], denylist=["sspl-1.0"])
        self.assertEqual(evaluate_component("db", "SSPL-1.0", policy).decision, DENY)

    def test_gate_passes(self) -> None:
        report = evaluate_gate(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "Apache-2.0 OR GPL-2.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])

    def test_gate_fails_closed(self) -> None:
        report = evaluate_gate(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "review", "license": "MPL-2.0"},
                {"name": "bad-syntax", "license": "MIT XOR Apache-2.0"},
                {"name": "no-license"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        self.assertEqual([d.name for d in report.denied], ["bad-syntax", "no-license"])
        self.assertEqual([d.name for d in report.needs_review], ["review"])
        self.assertIn("invalid expression", report.denied[0].reason)
        self.assertEqual(report.denied[1].reason, "missing license")

    def test_gate_review_status(self) -> None:
        report = evaluate_gate([{"name": "lib", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, REVIEW)


if __name__ == "__main__":
    unittest.main()
