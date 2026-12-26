import unittest

from repo_ready.license_gate_d26o7c_198 import (
    ALLOW,
    DENY,
    REVIEW,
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
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only", "MPL-2.0"}),
)


class TestParseExpression(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Disjunction(LicenseTerm("MIT"), Conjunction(LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            Conjunction(
                Disjunction(LicenseTerm("MIT"), LicenseTerm("Apache-2.0")),
                Disjunction(LicenseTerm("BSD-3-Clause"), Conjunction(LicenseTerm("ISC"), LicenseTerm("Zlib"))),
            ),
        )

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            Disjunction(LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT")),
        )
        self.assertEqual(str(node.left), "GPL-2.0-only WITH Classpath-exception-2.0")

    def test_license_ref_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-acme AND GPL-2.0+"),
            Conjunction(LicenseTerm("LicenseRef-acme"), LicenseTerm("GPL-2.0+")),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        cases = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT Apache-2.0",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT) WITH Classpath-exception-2.0",
            "MIT AND OR Apache-2.0",
        ]
        for expression in cases:
            with self.subTest(expression=expression), self.assertRaises(LicenseExpressionError):
                parse_expression(expression)

    def test_unknown_operators_raise(self) -> None:
        for expression in ["MIT XOR Apache-2.0", "MIT & Apache-2.0", "MIT | Apache-2.0", "MIT NOT Apache-2.0"]:
            with self.subTest(expression=expression), self.assertRaises(LicenseExpressionError):
                parse_expression(expression)

    def test_lowercase_operator_is_rejected(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "'and' must be written as 'AND'"):
            parse_expression("MIT and Apache-2.0")

    def test_non_string_is_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(evaluate_expression("MIT", POLICY)[0], ALLOW)
        self.assertEqual(evaluate_expression("MPL-2.0", POLICY)[0], REVIEW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY)[0], DENY)

    def test_unlisted_license_fails_closed(self) -> None:
        decision, reasons = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(decision, DENY)
        self.assertEqual(reasons, ("WTFPL: not on the allowlist",))

    def test_lookup_is_case_insensitive(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY)[0], ALLOW)

    def test_or_picks_best_and_and_picks_worst(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY)[0], ALLOW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only AND MIT", POLICY)[0], DENY)
        self.assertEqual(evaluate_expression("MPL-2.0 AND MIT", POLICY)[0], REVIEW)

    def test_nested_precedence_changes_outcome(self) -> None:
        # AND binds first: MIT OR (Apache-2.0 AND AGPL) -> MIT is available.
        self.assertEqual(evaluate_expression("MIT OR Apache-2.0 AND AGPL-3.0-only", POLICY)[0], ALLOW)
        # Parentheses force AGPL into every choice.
        self.assertEqual(evaluate_expression("(MIT OR Apache-2.0) AND AGPL-3.0-only", POLICY)[0], DENY)
        self.assertEqual(
            evaluate_expression("(AGPL-3.0-only OR (MPL-2.0 AND (MIT OR SSPL-1.0))) AND Apache-2.0", POLICY)[0],
            REVIEW,
        )

    def test_with_exception_matches_whole_term_first(self) -> None:
        decision, reasons = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(decision, ALLOW)
        self.assertEqual(reasons, ("GPL-2.0-only WITH Classpath-exception-2.0: on the allowlist",))

    def test_with_exception_falls_back_to_license_id(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH GCC-exception-2.0", POLICY)[0], REVIEW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only WITH Classpath-exception-2.0", POLICY)[0], DENY)

    def test_and_collects_reasons_of_worst_operands(self) -> None:
        decision, reasons = evaluate_expression("SSPL-1.0 AND MIT AND AGPL-3.0-only", POLICY)
        self.assertEqual(decision, DENY)
        self.assertEqual(reasons, ("SSPL-1.0: on the denylist", "AGPL-3.0-only: on the denylist"))

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"MIT"}))
        self.assertEqual(evaluate_expression("MIT", policy)[0], DENY)

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)


class TestEvaluateInventory(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.32.0", "license": "Apache-2.0"},
                {"name": "click", "version": "8.1.7", "license": "BSD-3-Clause OR AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW])

    def test_copyleft_component_needs_review(self) -> None:
        report = evaluate_inventory([{"name": "chardet", "version": "5.2.0", "license": "LGPL-2.1-only"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")
        self.assertEqual(report.decisions[0].reasons, ("LGPL-2.1-only: copyleft, needs review",))

    def test_denied_component_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "weak", "version": "2.0", "license": "MPL-2.0"},
                {"name": "bad", "version": "3.0", "license": "SSPL-1.0"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertEqual(
            [(item.name, item.version, item.decision) for item in report.decisions],
            [("ok", "1.0", ALLOW), ("weak", "2.0", REVIEW), ("bad", "3.0", DENY)],
        )

    def test_malformed_or_missing_license_denies_component(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "broken", "version": "1.0", "license": "MIT XOR Apache-2.0"},
                {"name": "missing", "version": "1.0"},
                {"name": "blank", "version": "1.0", "license": "  "},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        broken, missing, blank = report.decisions
        self.assertEqual(broken.decision, DENY)
        self.assertTrue(broken.reasons[0].startswith("malformed license expression:"))
        self.assertEqual(missing.reasons, ("missing license expression",))
        self.assertEqual(blank.decision, DENY)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
