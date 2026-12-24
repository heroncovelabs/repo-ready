import unittest

from repo_ready.license_gate_m23_b04 import (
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
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denylist={"AGPL-3.0-only", "GPL-2.0-only"},
    copyleft_review={"LGPL-2.1-only", "MPL-2.0", "GPL-3.0-only WITH GCC-exception-3.1"},
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Disjunction(LicenseTerm("MIT"), Conjunction(LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))),
        )
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 OR BSD-3-Clause"),
            Disjunction(Conjunction(LicenseTerm("MIT"), LicenseTerm("Apache-2.0")), LicenseTerm("BSD-3-Clause")),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (MPL-2.0 AND ISC))"),
            Conjunction(
                Disjunction(LicenseTerm("MIT"), LicenseTerm("Apache-2.0")),
                Disjunction(LicenseTerm("BSD-3-Clause"), Conjunction(LicenseTerm("MPL-2.0"), LicenseTerm("ISC"))),
            ),
        )

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Disjunction(LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT")),
        )

    def test_license_refs_and_or_later_suffix(self) -> None:
        self.assertEqual(
            parse_expression("DocumentRef-x:LicenseRef-y AND GPL-2.0+"),
            Conjunction(LicenseTerm("DocumentRef-x:LicenseRef-y"), LicenseTerm("GPL-2.0+")),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for expression in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT WITH",
            "MIT WITH AND",
            "MIT WITH a WITH b",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "MIT (ISC)",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operators_raise(self) -> None:
        for expression in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT & ISC", "MIT || ISC", "MIT/ISC"):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(evaluate_expression("MIT", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("mit", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("MPL-2.0", POLICY), REVIEW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY), DENY)

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(evaluate_expression("WTFPL", POLICY), DENY)

    def test_or_picks_best_and_and_picks_worst(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only AND MIT", POLICY), DENY)
        self.assertEqual(evaluate_expression("MPL-2.0 AND MIT", POLICY), REVIEW)

    def test_nested_precedence_changes_verdict(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR AGPL-3.0-only AND Apache-2.0", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("(MIT OR AGPL-3.0-only) AND Apache-2.0", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("MIT AND AGPL-3.0-only OR MPL-2.0", POLICY), REVIEW)
        self.assertEqual(evaluate_expression("MIT AND (AGPL-3.0-only OR WTFPL)", POLICY), DENY)

    def test_with_exception_entry_overrides_base_license(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only", POLICY), DENY)
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("GPL-3.0-only WITH GCC-exception-3.1", POLICY), REVIEW)

    def test_with_unlisted_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH Autoconf-exception-2.0", POLICY), DENY)
        self.assertEqual(evaluate_expression("Apache-2.0 WITH LLVM-exception", POLICY), ALLOW)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist={"MIT"}, denylist={"mit"})
        self.assertEqual(evaluate_expression("MIT", policy), DENY)


class TestInventoryGate(unittest.TestCase):
    def test_all_allowed_inventory_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.32.0", "license": "Apache-2.0"},
                {"name": "click", "version": "8.1.7", "license": "BSD-3-Clause OR MIT"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([decision.name for decision in report.decisions], ["click", "requests"])

    def test_copyleft_component_needs_review(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "LGPL-2.1-only"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual([decision.name for decision in report.by_verdict(REVIEW)], ["b"])
        self.assertEqual(report.by_verdict(REVIEW)[0].reasons, ("LGPL-2.1-only: copyleft, needs review",))

    def test_denied_component_fails_gate(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "MPL-2.0"},
                {"name": "c", "version": "1.0", "license": "MIT AND AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        denied = report.by_verdict(DENY)
        self.assertEqual([decision.name for decision in denied], ["c"])
        self.assertEqual(denied[0].reasons, ("MIT: allowlisted", "AGPL-3.0-only: denylisted"))

    def test_malformed_or_missing_expression_fails_closed(self) -> None:
        bad = evaluate_component({"name": "bad", "license": "MIT XOR ISC"}, POLICY)
        self.assertEqual(bad.verdict, DENY)
        self.assertTrue(bad.reasons[0].startswith("invalid license expression:"))
        for component in ({"name": "missing"}, {"name": "blank", "license": " "}, {"name": "list", "license": ["MIT"]}):
            with self.subTest(component=component):
                decision = evaluate_component(component, POLICY)
                self.assertEqual(decision.verdict, DENY)
                self.assertEqual(decision.reasons, ("missing license expression",))

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
