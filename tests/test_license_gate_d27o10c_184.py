import unittest

from repo_ready.license_gate_d27o10c_184 import (
    ALLOW,
    DENY,
    REVIEW,
    Component,
    Conjunction,
    Disjunction,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only", "GPL-2.0-only"}),
    copyleft_review=frozenset({"LGPL-2.1-only", "MPL-2.0"}),
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT "), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Disjunction((LicenseTerm("MIT"), Conjunction((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))")
        self.assertEqual(
            node,
            Conjunction(
                (
                    Disjunction((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    Disjunction((LicenseTerm("BSD-3-Clause"), LicenseTerm("ISC"))),
                )
            ),
        )
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")

    def test_with_exception_binds_tightest(self) -> None:
        node = parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            Disjunction((LicenseTerm("GPL-2.0-or-later", "Classpath-exception-2.0"), LicenseTerm("MIT"))),
        )

    def test_license_ref_and_plus_suffix(self) -> None:
        node = parse_expression("LicenseRef-Custom AND GPL-2.0+ AND DocumentRef-x:LicenseRef-y")
        self.assertEqual(
            node,
            Conjunction((LicenseTerm("LicenseRef-Custom"), LicenseTerm("GPL-2.0+"), LicenseTerm("DocumentRef-x:LicenseRef-y"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, text: str, message: str) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression(text)
        self.assertIn(message, str(caught.exception))

    def test_empty(self) -> None:
        self.assert_rejected("   ", "empty")

    def test_unknown_operator(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")

    def test_lowercase_operator_is_unknown(self) -> None:
        self.assert_rejected("MIT and Apache-2.0", "unknown operator 'and'")

    def test_invalid_character(self) -> None:
        self.assert_rejected("MIT & Apache-2.0", "invalid character '&'")

    def test_dangling_operator(self) -> None:
        self.assert_rejected("MIT AND", "unexpected end")
        self.assert_rejected("OR MIT", "expected a license identifier")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0", "missing ')'")
        self.assert_rejected("MIT)", "unbalanced ')'")
        self.assert_rejected("()", "expected a license identifier")

    def test_with_without_exception(self) -> None:
        self.assert_rejected("GPL-2.0-only WITH", "after WITH")
        self.assert_rejected("GPL-2.0-only WITH (MIT)", "after WITH")

    def test_non_string(self) -> None:
        self.assert_rejected(None, "must be a string")  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_precedence_affects_result(self) -> None:
        allowed = {"MIT"}
        self.assertTrue(evaluate_expression("MIT OR Apache-2.0 AND GPL-3.0-only", allowed))
        self.assertFalse(evaluate_expression("(MIT OR Apache-2.0) AND GPL-3.0-only", allowed))

    def test_nested(self) -> None:
        allowed = {"apache-2.0", "ISC"}
        self.assertTrue(evaluate_expression("(MIT OR (Apache-2.0 AND ISC)) AND (GPL-3.0-only OR ISC)", allowed))
        self.assertFalse(evaluate_expression("(MIT OR (Apache-2.0 AND BSD-2-Clause)) AND ISC", allowed))

    def test_with_exception(self) -> None:
        self.assertTrue(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", {"GPL-2.0-only"}))
        self.assertTrue(
            evaluate_expression(
                "GPL-2.0-only WITH Classpath-exception-2.0", {"GPL-2.0-only WITH Classpath-exception-2.0"}
            )
        )
        self.assertFalse(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", {"MIT"}))

    def test_malformed_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR OR Apache-2.0", {"MIT"})


class TestPolicyGate(unittest.TestCase):
    def decide(self, expression: str):
        return evaluate_inventory([Component("pkg", expression)], POLICY).decisions[0]

    def test_allowlisted_passes(self) -> None:
        report = evaluate_inventory([Component("a", "MIT"), Component("b", "Apache-2.0 AND BSD-3-Clause")], POLICY)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])
        self.assertEqual(report.status, ALLOW)
        self.assertTrue(report.passed)

    def test_or_picks_best_alternative(self) -> None:
        decision = self.decide("GPL-2.0-only OR MIT")
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.licenses, ("MIT",))

    def test_and_takes_worst_term(self) -> None:
        decision = self.decide("MIT AND AGPL-3.0-only")
        self.assertEqual(decision.decision, DENY)
        self.assertIn("AGPL-3.0-only is denylisted", decision.reason)

    def test_copyleft_review(self) -> None:
        decision = self.decide("(MIT AND LGPL-2.1-only) OR AGPL-3.0-only")
        self.assertEqual(decision.decision, REVIEW)
        self.assertEqual(decision.licenses, ("LGPL-2.1-only", "MIT"))
        self.assertIn("needs review", decision.reason)

    def test_with_exception_allowlisted_over_denied_base(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0").decision, ALLOW)
        self.assertEqual(self.decide("GPL-2.0-only").decision, DENY)
        self.assertEqual(self.decide("GPL-2.0-only WITH Autoconf-exception-2.0").decision, DENY)

    def test_with_exception_falls_back_to_base(self) -> None:
        self.assertEqual(self.decide("MPL-2.0 WITH Some-exception").decision, REVIEW)

    def test_unknown_license_fails_closed(self) -> None:
        decision = self.decide("WTFPL")
        self.assertEqual(decision.decision, DENY)
        self.assertIn("not on any policy list", decision.reason)

    def test_malformed_expression_fails_closed(self) -> None:
        decision = self.decide("MIT XOR Apache-2.0")
        self.assertEqual(decision.decision, DENY)
        self.assertIn("malformed license expression", decision.reason)

    def test_case_insensitive_matching(self) -> None:
        self.assertEqual(self.decide("mit").decision, ALLOW)

    def test_report_status(self) -> None:
        review = evaluate_inventory([Component("a", "MIT"), Component("b", "MPL-2.0")], POLICY)
        self.assertEqual(review.status, REVIEW)
        self.assertFalse(review.passed)
        failed = evaluate_inventory([Component("a", "MPL-2.0"), Component("b", "AGPL-3.0-only")], POLICY)
        self.assertEqual(failed.status, DENY)
        self.assertEqual([d.name for d in failed.decisions], ["a", "b"])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
