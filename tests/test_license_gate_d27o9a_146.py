import unittest

from repo_ready.license_gate_d27o9a_146 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpr,
    License,
    LicenseExpressionError,
    LicensePolicy,
    OrExpr,
    WithException,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "WTFPL", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denied={"AGPL-3.0-only", "GPL-2.0-only"},
    review={"LGPL-2.1-only", "MPL-2.0"},
)


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        # A OR B AND C  ==  A OR (B AND C)
        tree = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            tree,
            OrExpr(License("MIT"), AndExpr(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        tree = parse_expression("(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")
        self.assertEqual(
            tree,
            AndExpr(
                OrExpr(License("MIT"), License("Apache-2.0")),
                OrExpr(License("BSD-3-Clause"), License("ISC")),
            ),
        )

    def test_deeply_nested_precedence(self) -> None:
        tree = parse_expression("A OR ((B OR C) AND D)")
        self.assertEqual(
            tree,
            OrExpr(
                License("A"),
                AndExpr(OrExpr(License("B"), License("C")), License("D")),
            ),
        )

    def test_with_exception_parsed_as_leaf(self) -> None:
        tree = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            tree,
            OrExpr(
                WithException(License("GPL-2.0-only"), "Classpath-exception-2.0"),
                License("MIT"),
            ),
        )

    def test_with_binds_tighter_than_and(self) -> None:
        tree = parse_expression("MIT AND GPL-2.0-only WITH GCC-exception-3.1")
        self.assertEqual(
            tree,
            AndExpr(License("MIT"), WithException(License("GPL-2.0-only"), "GCC-exception-3.1")),
        )

    def test_or_later_plus_suffix_and_case_insensitive_operators(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))
        self.assertEqual(parse_expression("mit or isc"), OrExpr(License("mit"), License("isc")))


class TestSyntaxErrors(unittest.TestCase):
    def assertSyntaxError(self, text: str) -> None:
        with self.assertRaises(LicenseExpressionError, msg=text):
            parse_expression(text)

    def test_empty_expression(self) -> None:
        self.assertSyntaxError("")
        self.assertSyntaxError("   ")

    def test_dangling_operator(self) -> None:
        self.assertSyntaxError("MIT AND")
        self.assertSyntaxError("OR MIT")
        self.assertSyntaxError("MIT OR")

    def test_unbalanced_parentheses(self) -> None:
        self.assertSyntaxError("(MIT OR ISC")
        self.assertSyntaxError("MIT OR ISC)")
        self.assertSyntaxError("()")

    def test_unknown_operator_rejected(self) -> None:
        self.assertSyntaxError("MIT XOR ISC")
        self.assertSyntaxError("MIT & ISC")
        self.assertSyntaxError("MIT || ISC")

    def test_with_without_exception(self) -> None:
        self.assertSyntaxError("GPL-2.0-only WITH")
        self.assertSyntaxError("GPL-2.0-only WITH AND MIT")

    def test_with_on_compound_expression_rejected(self) -> None:
        self.assertSyntaxError("(MIT OR ISC) WITH GCC-exception-3.1")

    def test_stray_characters_rejected(self) -> None:
        self.assertSyntaxError("MIT;")
        self.assertSyntaxError("MIT,ISC")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluation(unittest.TestCase):
    def test_allowed_license(self) -> None:
        self.assertEqual(evaluate_expression("MIT", POLICY)[0], ALLOW)

    def test_denied_license(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY)[0], DENY)

    def test_review_license(self) -> None:
        self.assertEqual(evaluate_expression("LGPL-2.1-only", POLICY)[0], REVIEW)

    def test_unlisted_license_denied(self) -> None:
        decision, reason = evaluate_expression("Totally-Unknown-1.0", POLICY)
        self.assertEqual(decision, DENY)
        self.assertIn("no policy list", reason)

    def test_or_takes_best_of_denied_and_unknown_is_not_allowed(self) -> None:
        # Regression: one half forbidden, the other unknown, must not pass.
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR Unknown-X", POLICY)[0], DENY)

    def test_or_takes_best_option(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY)[0], ALLOW)
        self.assertEqual(evaluate_expression("LGPL-2.1-only OR AGPL-3.0-only", POLICY)[0], REVIEW)

    def test_and_takes_worst_option(self) -> None:
        self.assertEqual(evaluate_expression("MIT AND AGPL-3.0-only", POLICY)[0], DENY)
        self.assertEqual(evaluate_expression("MIT AND LGPL-2.1-only", POLICY)[0], REVIEW)
        self.assertEqual(evaluate_expression("MIT AND WTFPL", POLICY)[0], ALLOW)

    def test_nested_and_or_precedence_evaluates(self) -> None:
        # MIT OR (AGPL AND MIT): OR picks MIT -> allow.
        self.assertEqual(evaluate_expression("MIT OR AGPL-3.0-only AND MIT", POLICY)[0], ALLOW)
        # (MIT OR AGPL) is allow; AND with LGPL (review) takes the worse: review
        self.assertEqual(evaluate_expression("(MIT OR AGPL-3.0-only) AND LGPL-2.1-only", POLICY)[0], REVIEW)

    def test_with_exception_whole_term_allowed_although_base_denied(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)[0],
            ALLOW,
        )

    def test_with_exception_falls_back_to_base_license(self) -> None:
        # Whole term not listed; base GPL-2.0-only is denied.
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", POLICY)[0], DENY)

    def test_with_exception_base_allowed_when_whole_unlisted(self) -> None:
        policy = LicensePolicy(allowed={"MIT"})
        self.assertEqual(evaluate_expression("MIT WITH Foo-exception", policy)[0], ALLOW)

    def test_whole_with_term_deny_overrides_allowed_base(self) -> None:
        policy = LicensePolicy(allowed={"GPL-2.0-only"}, denied={"GPL-2.0-only WITH Bad-exception"})
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH Bad-exception", policy)[0], DENY)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowed={"MIT"}, denied={"MIT"})
        self.assertEqual(evaluate_expression("MIT", policy)[0], DENY)

    def test_review_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowed={"MIT"}, review={"MIT"})
        self.assertEqual(evaluate_expression("MIT", policy)[0], REVIEW)

    def test_ids_case_insensitive(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY)[0], ALLOW)
        self.assertEqual(evaluate_expression("agpl-3.0-only", POLICY)[0], DENY)
        self.assertEqual(
            evaluate_expression("gpl-2.0-only with CLASSPATH-EXCEPTION-2.0", POLICY)[0],
            ALLOW,
        )

    def test_malformed_expression_raises_from_evaluate(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT AND", POLICY)


class TestInventoryGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "version": "1", "license": "MIT"}, {"name": "b", "license": "WTFPL"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])
        self.assertEqual(report.counts, {ALLOW: 2, REVIEW: 0, DENY: 0})

    def test_denied_component_fails_gate_with_reason(self) -> None:
        report = evaluate_inventory([{"name": "x", "version": "2", "license": "AGPL-3.0-only"}], POLICY)
        self.assertFalse(report.passed)
        d = report.decisions[0]
        self.assertEqual((d.name, d.version, d.decision), ("x", "2", DENY))
        self.assertIn("AGPL-3.0-only", d.reason)

    def test_review_component_fails_gate(self) -> None:
        report = evaluate_inventory([{"name": "y", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].decision, REVIEW)

    def test_missing_license_denied_and_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [{"name": "nolic"}, {"name": "ok", "license": "MIT"}, {"name": "blank", "license": "  "}],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [DENY, ALLOW, DENY])
        self.assertIn("missing", report.decisions[0].reason)
        self.assertEqual(report.decisions[1].decision, ALLOW)

    def test_malformed_license_denied_and_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [{"name": "bad", "license": "MIT XOR ISC"}, {"name": "ok", "license": "Apache-2.0"}],
            POLICY,
        )
        self.assertFalse(report.passed)
        bad, ok = report.decisions
        self.assertEqual(bad.decision, DENY)
        self.assertIn("malformed", bad.reason)
        self.assertEqual(ok.decision, ALLOW)

    def test_non_string_license_denied(self) -> None:
        report = evaluate_inventory([{"name": "n", "license": 42}], POLICY)
        self.assertEqual(report.decisions[0].decision, DENY)

    def test_empty_inventory_passes(self) -> None:
        report = evaluate_inventory([], POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(report.decisions, ())


if __name__ == "__main__":
    unittest.main()
