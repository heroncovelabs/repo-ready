import unittest

from repo_ready.license_gate_d24a6_216 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpression,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"GPL-2.0-only", "AGPL-3.0-only"}),
    copyleft_review=frozenset({"LGPL-2.1-only", "MPL-2.0"}),
)


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpression(
                (
                    LicenseTerm("MIT"),
                    AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))),
                )
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))"),
            AndExpression(
                (
                    OrExpression((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    OrExpression((LicenseTerm("BSD-3-Clause"), LicenseTerm("ISC"))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            OrExpression(
                (LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT"))
            ),
        )

    def test_or_later_and_license_ref(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-acme:Internal"),
            AndExpression((LicenseTerm("GPL-2.0+"), LicenseTerm("LicenseRef-acme:Internal"))),
        )

    def test_round_trip_rendering(self) -> None:
        text = "(MIT OR Apache-2.0) AND GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertEqual(str(parse_expression(text)), text)


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for text in [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT AND AND Apache-2.0",
            "MIT WITH Foo-exception+",
        ]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ["MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT Apache-2.0"]:
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(text)

    def test_invalid_characters_raise(self) -> None:
        for text in ["MIT & Apache-2.0", "MIT | Apache-2.0", "MIT, Apache-2.0"]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluation(unittest.TestCase):
    def decide(self, text: str) -> str:
        return evaluate_expression(parse_expression(text), POLICY)[0]

    def test_or_picks_most_favourable(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only OR MIT"), ALLOW)
        self.assertEqual(self.decide("GPL-2.0-only OR MPL-2.0"), REVIEW)

    def test_and_imposes_least_favourable(self) -> None:
        self.assertEqual(self.decide("MIT AND MPL-2.0"), REVIEW)
        self.assertEqual(self.decide("MIT AND AGPL-3.0-only"), DENY)

    def test_nested_precedence(self) -> None:
        # AND binds tighter: MIT OR (AGPL AND Apache) -> MIT is allowed.
        self.assertEqual(self.decide("MIT OR AGPL-3.0-only AND Apache-2.0"), ALLOW)
        # Parentheses force (MIT OR AGPL) AND AGPL -> denied.
        self.assertEqual(self.decide("(MIT OR AGPL-3.0-only) AND AGPL-3.0-only"), DENY)
        self.assertEqual(
            self.decide("((MIT AND MPL-2.0) OR (Apache-2.0 AND BSD-3-Clause)) AND LGPL-2.1-only"),
            REVIEW,
        )

    def test_with_exception_matches_before_bare_id(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(self.decide("GPL-2.0-only"), DENY)
        # An exception not on any list falls back to the bare id decision.
        self.assertEqual(self.decide("MPL-2.0 WITH Some-exception"), REVIEW)

    def test_unknown_license_fails_closed(self) -> None:
        decision, reasons = evaluate_expression(parse_expression("WTFPL"), POLICY)
        self.assertEqual(decision, DENY)
        self.assertIn("not covered", reasons[0])

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(self.decide("mit"), ALLOW)


class TestPolicyGate(unittest.TestCase):
    def test_inventory_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.31.0", "license": "Apache-2.0"},
                {"name": "click", "license": "BSD-3-Clause OR GPL-2.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([d.name for d in report.decisions], ["click", "requests"])

    def test_inventory_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "weak", "license": "LGPL-2.1-only AND MIT"},
                {"name": "strong", "license": "AGPL-3.0-only"},
                {"name": "broken", "license": "MIT XOR Apache-2.0"},
                {"name": "missing"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        decisions = {d.name: d.decision for d in report.decisions}
        self.assertEqual(
            decisions,
            {"ok": ALLOW, "weak": REVIEW, "strong": DENY, "broken": DENY, "missing": DENY},
        )
        self.assertEqual(
            [d.name for d in report.by_decision(DENY)], ["broken", "missing", "strong"]
        )

    def test_review_status_blocks_pass(self) -> None:
        report = evaluate_inventory([{"name": "a", "license": "MPL-2.0"}], POLICY)
        self.assertEqual(report.status, REVIEW)
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].reasons, ("MPL-2.0 requires copyleft review",))

    def test_malformed_component_reason(self) -> None:
        decision = evaluate_component({"name": "x", "license": "(MIT"}, POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertTrue(decision.reasons[0].startswith("malformed license expression"))

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"MIT"}))
        self.assertEqual(evaluate_component({"name": "x", "license": "MIT"}, policy).decision, DENY)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
