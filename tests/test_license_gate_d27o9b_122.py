import unittest

from repo_ready.license_gate_d27o9b_122 import (
    Component,
    Compound,
    License,
    LicenseExpressionError,
    LicensePolicy,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression(" MIT "), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Compound("OR", (License("MIT"), Compound("AND", (License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (ISC OR (Zlib AND 0BSD))"),
            Compound(
                "AND",
                (
                    Compound("OR", (License("MIT"), License("Apache-2.0"))),
                    Compound("OR", (License("ISC"), Compound("AND", (License("Zlib"), License("0BSD"))))),
                ),
            ),
        )

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            Compound("OR", (License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )
        self.assertEqual(str(node), "GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")

    def test_license_ref_identifiers(self) -> None:
        self.assertEqual(parse_expression("LicenseRef-Acme-1.0"), License("LicenseRef-Acme-1.0"))
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))

    def test_syntax_errors(self) -> None:
        malformed = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT OR OR Apache-2.0",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT (Apache-2.0)",
            "MIT WITH",
            "WITH Classpath-exception-2.0",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "MIT WITH AND",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
        ]
        for text in malformed:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_are_rejected(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT NOT Apache-2.0"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(text)

    def test_non_string_is_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_precedence_affects_result(self) -> None:
        accepted = {"MIT"}
        self.assertTrue(evaluate_expression("MIT OR Apache-2.0 AND GPL-3.0-only", accepted))
        self.assertFalse(evaluate_expression("(MIT OR Apache-2.0) AND GPL-3.0-only", accepted))

    def test_nested_expression(self) -> None:
        expression = "(GPL-3.0-only OR (MIT AND (ISC OR Zlib))) AND BSD-3-Clause"
        self.assertTrue(evaluate_expression(expression, {"mit", "zlib", "bsd-3-clause"}))
        self.assertFalse(evaluate_expression(expression, {"MIT", "BSD-3-Clause"}))

    def test_with_exception_matches_full_form_or_base(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(evaluate_expression(expression, {"GPL-2.0-only WITH Classpath-exception-2.0"}))
        self.assertTrue(evaluate_expression(expression, {"GPL-2.0-only"}))
        self.assertFalse(evaluate_expression("GPL-2.0-only", {"GPL-2.0-only WITH Classpath-exception-2.0"}))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", {"MIT"})


class TestEvaluateComponents(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = LicensePolicy(
            allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
            deny=frozenset({"AGPL-3.0-only", "GPL-2.0-only"}),
            copyleft_review=frozenset({"LGPL-2.1-only", "MPL-2.0"}),
        )

    def decide(self, expression: str) -> tuple[str, str]:
        report = evaluate_components([Component("pkg", expression, "1.0")], self.policy)
        decision = report.decisions[0]
        return decision.decision, decision.reason

    def test_allowlisted_inventory_passes(self) -> None:
        report = evaluate_components(
            [Component("a", "MIT"), Component("b", "apache-2.0 OR AGPL-3.0-only"), Component("c", "BSD-3-Clause")],
            self.policy,
        )
        self.assertEqual([item.decision for item in report.decisions], ["allow", "allow", "allow"])
        self.assertEqual(report.outcome, "pass")
        self.assertTrue(report.passed)

    def test_denylisted_component_fails_gate(self) -> None:
        report = evaluate_components([Component("a", "MIT"), Component("b", "AGPL-3.0-only", "2.1")], self.policy)
        denied = report.decisions[1]
        self.assertEqual((denied.name, denied.version, denied.decision), ("b", "2.1", "deny"))
        self.assertIn("denylist", denied.reason)
        self.assertEqual(report.outcome, "fail")
        self.assertFalse(report.passed)

    def test_copyleft_review(self) -> None:
        report = evaluate_components([Component("a", "MIT"), Component("b", "MPL-2.0")], self.policy)
        self.assertEqual(report.decisions[1].decision, "review")
        self.assertIn("copyleft review", report.decisions[1].reason)
        self.assertEqual(report.outcome, "review")
        self.assertFalse(report.passed)

    def test_and_takes_worst_or_takes_best(self) -> None:
        self.assertEqual(self.decide("MIT AND LGPL-2.1-only")[0], "review")
        self.assertEqual(self.decide("MIT AND AGPL-3.0-only")[0], "deny")
        self.assertEqual(self.decide("LGPL-2.1-only OR MIT")[0], "allow")
        self.assertEqual(self.decide("AGPL-3.0-only OR MPL-2.0")[0], "review")
        self.assertEqual(self.decide("MIT OR Apache-2.0 AND AGPL-3.0-only")[0], "allow")
        self.assertEqual(self.decide("(MIT OR Apache-2.0) AND AGPL-3.0-only")[0], "deny")

    def test_unlisted_license_is_denied(self) -> None:
        decision, reason = self.decide("WTFPL")
        self.assertEqual(decision, "deny")
        self.assertIn("not on the allowlist", reason)

    def test_with_exception_full_form_overrides_base(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0")[0], "allow")
        self.assertEqual(self.decide("GPL-2.0-only WITH Autoconf-exception-2.0")[0], "deny")
        self.assertEqual(self.decide("MPL-2.0 WITH Some-exception")[0], "review")

    def test_most_restrictive_list_wins(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"MIT"}))
        report = evaluate_components([Component("a", "MIT")], policy)
        self.assertEqual(report.decisions[0].decision, "deny")

    def test_malformed_expression_fails_closed(self) -> None:
        report = evaluate_components([Component("a", "MIT XOR Apache-2.0"), Component("b", "")], self.policy)
        self.assertEqual([item.decision for item in report.decisions], ["deny", "deny"])
        self.assertIn("malformed license expression", report.decisions[0].reason)
        self.assertEqual(report.outcome, "fail")

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_components([], self.policy).passed)

    def test_malformed_policy_entry_is_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            LicensePolicy(allow=frozenset({"MIT OR Apache-2.0"}))


if __name__ == "__main__":
    unittest.main()
