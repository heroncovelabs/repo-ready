import unittest

from repo_ready.license_gate_d27o9a_073 import (
    AndExpression,
    Component,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"}),
)


def decide(text: str) -> str:
    return evaluate_expression(parse_expression(text), POLICY)[0]


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only"),
            OrExpression((LicenseTerm("MIT"), AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("GPL-3.0-only"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND GPL-3.0-only"),
            AndExpression((OrExpression((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))), LicenseTerm("GPL-3.0-only"))),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("((MIT AND (BSD-3-Clause OR ISC)))"),
            AndExpression((LicenseTerm("MIT"), OrExpression((LicenseTerm("BSD-3-Clause"), LicenseTerm("ISC"))))),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            OrExpression((LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT"))),
        )

    def test_license_ref_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-Custom AND GPL-2.0+"),
            AndExpression((LicenseTerm("LicenseRef-Custom"), LicenseTerm("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT OR OR Apache-2.0",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT WITH",
            "MIT WITH OR",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "(MIT NOT Apache-2.0)"):
            with self.subTest(text=text), self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                parse_expression(text)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluation(unittest.TestCase):
    def test_list_membership(self) -> None:
        self.assertEqual(decide("MIT"), "allow")
        self.assertEqual(decide("mit"), "allow")
        self.assertEqual(decide("GPL-3.0-only"), "review")
        self.assertEqual(decide("AGPL-3.0-only"), "deny")

    def test_unknown_license_fails_closed(self) -> None:
        self.assertEqual(decide("WTFPL"), "deny")

    def test_or_picks_most_permissive_option(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), "allow")

    def test_and_requires_every_operand(self) -> None:
        self.assertEqual(decide("MIT AND GPL-3.0-only"), "review")
        self.assertEqual(decide("MIT AND SSPL-1.0"), "deny")

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(decide("MIT OR SSPL-1.0 AND Apache-2.0"), "allow")
        self.assertEqual(decide("(MIT OR SSPL-1.0) AND AGPL-3.0-only"), "deny")
        self.assertEqual(decide("(GPL-3.0-only OR (MIT AND Apache-2.0)) AND BSD-3-Clause"), "allow")

    def test_with_exception_matches_combined_entry(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")

    def test_with_exception_falls_back_to_bare_license(self) -> None:
        self.assertEqual(decide("GPL-3.0-only WITH GCC-exception-3.1"), "review")
        self.assertEqual(decide("AGPL-3.0-only WITH Some-exception"), "deny")

    def test_and_collects_reasons(self) -> None:
        decision, reasons = evaluate_expression(parse_expression("MIT AND GPL-3.0-only"), POLICY)
        self.assertEqual(decision, "review")
        self.assertEqual(reasons, ("MIT: allowlisted", "GPL-3.0-only: copyleft, requires review"))

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"MIT"}))
        self.assertEqual(evaluate_expression(LicenseTerm("MIT"), policy)[0], "deny")


class TestInventoryGate(unittest.TestCase):
    def test_gate_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [Component("requests", "Apache-2.0"), {"name": "click", "license": "BSD-3-Clause OR GPL-3.0-only"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report.decisions], ["allow", "allow"])

    def test_gate_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "MIT"),
                Component("copyleft", "LGPL-2.1-only"),
                Component("banned", "SSPL-1.0"),
                Component("broken", "MIT AND (Apache-2.0"),
                Component("unlicensed", None),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(
            {item.component.name: item.decision for item in report.decisions},
            {"ok": "allow", "copyleft": "review", "banned": "deny", "broken": "deny", "unlicensed": "deny"},
        )
        self.assertEqual([item.component.name for item in report.by_decision("review")], ["copyleft"])
        broken = report.decisions[3]
        self.assertTrue(broken.reasons[0].startswith("malformed license expression:"))
        self.assertEqual(report.decisions[4].reasons, ("missing license expression",))

    def test_review_alone_blocks_gate(self) -> None:
        report = evaluate_inventory([Component("gpl", "GPL-2.0-only")], POLICY)
        self.assertFalse(report.passed)


if __name__ == "__main__":
    unittest.main()
