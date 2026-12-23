import unittest

from repo_ready.license_gate_m23_b04 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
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
    denylist=frozenset({"AGPL-3.0-only", "GPL-2.0-only"}),
    copyleft_review=frozenset({"LGPL-2.1-only", "MPL-2.0"}),
)


class TestParsing(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            node,
            And((Or((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("((MIT AND (Apache-2.0 OR MPL-2.0)) OR GPL-2.0-only)")
        self.assertEqual(
            node,
            Or(
                (
                    And((License("MIT"), Or((License("Apache-2.0"), License("MPL-2.0"))))),
                    License("GPL-2.0-only"),
                )
            ),
        )

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            Or((License("GPL-2.0-or-later", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_plus_and_license_ref_identifiers(self) -> None:
        node = parse_expression("GPL-2.0+ AND LicenseRef-Custom")
        self.assertEqual(node, And((License("GPL-2.0+"), License("LicenseRef-Custom"))))

    def test_round_trip_string(self) -> None:
        text = "(MIT OR Apache-2.0) AND GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertEqual(str(parse_expression(text)), text)


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, expression: object) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(expression)  # type: ignore[arg-type]

    def test_empty_and_blank(self) -> None:
        self.assertRejected("")
        self.assertRejected("   ")

    def test_unbalanced_parentheses(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0")
        self.assertRejected("MIT OR Apache-2.0)")
        self.assertRejected("()")

    def test_dangling_operators(self) -> None:
        self.assertRejected("MIT AND")
        self.assertRejected("OR MIT")
        self.assertRejected("MIT AND OR Apache-2.0")
        self.assertRejected("MIT WITH")
        self.assertRejected("MIT WITH (Classpath-exception-2.0)")

    def test_unknown_operators(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'and'"):
            parse_expression("MIT and Apache-2.0")

    def test_unsupported_characters(self) -> None:
        self.assertRejected("MIT & Apache-2.0")
        self.assertRejected("MIT, Apache-2.0")

    def test_non_string(self) -> None:
        self.assertRejected(None)
        self.assertRejected(42)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluation(unittest.TestCase):
    def test_or_picks_best_option(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only OR MIT", POLICY).verdict, ALLOW)

    def test_and_imposes_worst_option(self) -> None:
        decision = evaluate_expression("MIT AND MPL-2.0", POLICY)
        self.assertEqual(decision.verdict, REVIEW)
        self.assertEqual(decision.reasons, ("MIT is allowlisted", "MPL-2.0 is copyleft and requires review"))

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR Apache-2.0 AND AGPL-3.0-only", POLICY).verdict, ALLOW)
        self.assertEqual(evaluate_expression("(MIT OR Apache-2.0) AND AGPL-3.0-only", POLICY).verdict, DENY)

    def test_with_exception_full_form_overrides_denied_base(self) -> None:
        allowed = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(allowed.verdict, ALLOW)
        denied = evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", POLICY)
        self.assertEqual(denied.verdict, DENY)
        self.assertEqual(denied.reasons, ("GPL-2.0-only is denylisted",))

    def test_with_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(evaluate_expression("MIT WITH Some-exception", POLICY).verdict, ALLOW)

    def test_unknown_license_is_denied(self) -> None:
        decision = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(decision.verdict, DENY)
        self.assertEqual(decision.reasons, ("WTFPL is not in the allowlist",))

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).verdict, ALLOW)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"MIT"}))
        self.assertEqual(evaluate_expression("MIT", policy).verdict, DENY)

    def test_accepts_parsed_node(self) -> None:
        node = parse_expression("LGPL-2.1-only OR AGPL-3.0-only")
        self.assertEqual(evaluate_expression(node, POLICY).verdict, REVIEW)

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)


class TestInventoryGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.31.0", "license": "Apache-2.0"},
                {"name": "click", "version": "8.1.7", "license": "BSD-3-Clause OR GPL-2.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.verdict for d in report.decisions], [ALLOW, ALLOW])

    def test_per_component_decisions_and_failure(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "copyleft", "version": "2.0", "license": "LGPL-2.1-only"},
                {"name": "banned", "version": "3.0", "license": "AGPL-3.0-only"},
                {"name": "broken", "version": "4.0", "license": "MIT XOR Apache-2.0"},
                {"name": "missing", "version": "5.0"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        verdicts = {d.name: d.verdict for d in report.decisions}
        self.assertEqual(
            verdicts,
            {"ok": ALLOW, "copyleft": REVIEW, "banned": DENY, "broken": DENY, "missing": DENY},
        )
        self.assertEqual([d.name for d in report.with_verdict(REVIEW)], ["copyleft"])
        broken = report.decisions[3]
        self.assertEqual(broken.expression, "MIT XOR Apache-2.0")
        self.assertIn("invalid expression", broken.reasons[0])
        self.assertEqual(report.decisions[4].reasons, ("no license declared",))

    def test_review_only_does_not_pass(self) -> None:
        report = evaluate_inventory([{"name": "lib", "version": "1", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(report.passed)

    def test_non_string_license_is_denied(self) -> None:
        report = evaluate_inventory([{"name": "odd", "version": "1", "license": 7}], POLICY)
        self.assertEqual(report.decisions[0].verdict, DENY)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
