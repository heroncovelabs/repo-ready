import unittest

from repo_ready.license_gate_d25o1_154 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate,
    evaluate_component,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only", "MPL-2.0"}),
)


class TestParser(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))"),
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), License("ISC"))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )
        self.assertEqual(
            str(License("GPL-2.0-only", "Classpath-exception-2.0")),
            "GPL-2.0-only WITH Classpath-exception-2.0",
        )

    def test_syntax_errors(self) -> None:
        for text in [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT) WITH Classpath-exception-2.0",
            "MIT AND AND Apache-2.0",
            "MIT & Apache-2.0",
            "MIT/Apache-2.0",
        ]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_or_lowercase_operators_rejected(self) -> None:
        for text in ["MIT XOR Apache-2.0", "MIT or Apache-2.0", "MIT and Apache-2.0"]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError) as ctx:
                parse_expression(text)
            self.assertIn("unknown operator", str(ctx.exception))

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluate(unittest.TestCase):
    def test_precedence_in_evaluation(self) -> None:
        accepts = lambda lic: lic.identifier == "MIT"  # noqa: E731
        self.assertTrue(evaluate(parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"), accepts))
        self.assertFalse(evaluate(parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"), accepts))

    def test_with_exception_passed_to_predicate(self) -> None:
        accepts = lambda lic: lic.exception == "Classpath-exception-2.0"  # noqa: E731
        self.assertTrue(evaluate(parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"), accepts))
        self.assertFalse(evaluate(parse_expression("GPL-2.0-only"), accepts))


class TestPolicy(unittest.TestCase):
    def decide(self, expression: object) -> str:
        return evaluate_component("pkg", expression, POLICY).decision

    def test_allowlisted(self) -> None:
        decision = evaluate_component("pkg", "MIT", POLICY)
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.reasons, ("MIT: allowlisted",))

    def test_case_insensitive_identifiers(self) -> None:
        self.assertEqual(self.decide("mit AND apache-2.0"), ALLOW)

    def test_denylisted(self) -> None:
        self.assertEqual(self.decide("AGPL-3.0-only"), DENY)

    def test_unlisted_fails_closed(self) -> None:
        decision = evaluate_component("pkg", "WTFPL", POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reasons, ("WTFPL: not on allowlist",))

    def test_copyleft_review(self) -> None:
        self.assertEqual(self.decide("LGPL-2.1-only"), REVIEW)

    def test_or_picks_best_option(self) -> None:
        decision = evaluate_component("pkg", "AGPL-3.0-only OR MPL-2.0 OR MIT", POLICY)
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.reasons, ("MIT: allowlisted",))

    def test_and_imposes_worst_option(self) -> None:
        decision = evaluate_component("pkg", "MIT AND MPL-2.0", POLICY)
        self.assertEqual(decision.decision, REVIEW)
        self.assertEqual(decision.reasons, ("MIT: allowlisted", "MPL-2.0: copyleft review required"))
        self.assertEqual(self.decide("MIT AND (SSPL-1.0 OR MPL-2.0) AND AGPL-3.0-only"), DENY)

    def test_nested_precedence_decisions(self) -> None:
        self.assertEqual(self.decide("MIT OR SSPL-1.0 AND MPL-2.0"), ALLOW)
        self.assertEqual(self.decide("(MIT OR SSPL-1.0) AND MPL-2.0"), REVIEW)

    def test_with_exception_term_overrides_base_license(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(self.decide("GPL-2.0-only WITH GCC-exception-3.1"), REVIEW)
        self.assertEqual(self.decide("AGPL-3.0-only WITH Classpath-exception-2.0"), DENY)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"mit"}))
        self.assertEqual(evaluate_component("pkg", "MIT", policy).decision, DENY)

    def test_malformed_or_missing_expression_denied(self) -> None:
        for expression in ["MIT XOR Apache-2.0", "(MIT", "", None, 42]:
            with self.subTest(expression=expression):
                decision = evaluate_component("pkg", expression, POLICY)
                self.assertEqual(decision.decision, DENY)
        self.assertIn("invalid expression", evaluate_component("pkg", "(MIT", POLICY).reasons[0])


class TestInventory(unittest.TestCase):
    def test_gate_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "Apache-2.0 OR GPL-2.0-only"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])

    def test_gate_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "BSD-3-Clause"},
                {"name": "copyleft", "license": "MPL-2.0"},
                {"name": "banned", "license": "SSPL-1.0"},
                {"name": "broken", "license": "MIT AND"},
                {"name": "unlicensed"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(
            [(d.name, d.decision) for d in report.decisions],
            [("ok", ALLOW), ("copyleft", REVIEW), ("banned", DENY), ("broken", DENY), ("unlicensed", DENY)],
        )
        self.assertEqual([d.name for d in report.needs_review], ["copyleft"])
        self.assertEqual([d.name for d in report.denied], ["banned", "broken", "unlicensed"])

    def test_review_alone_fails_gate(self) -> None:
        report = evaluate_inventory([{"name": "lib", "license": "GPL-2.0-only"}], POLICY)
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
