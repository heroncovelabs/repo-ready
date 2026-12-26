import unittest

from repo_ready.license_gate_d25o6a_146 import (
    Conjunction,
    Disjunction,
    License,
    LicenseExpressionError,
    LicensePolicy,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy.from_lists(
    allowlist=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denylist=["AGPL-3.0-only", "GPL-2.0-only"],
    copyleft_review=["LGPL-2.1-only", "MPL-2.0"],
)


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT "), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Disjunction(License("MIT"), Conjunction(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR MPL-2.0))"),
            Conjunction(
                Disjunction(License("MIT"), License("Apache-2.0")),
                Disjunction(License("BSD-3-Clause"), License("MPL-2.0")),
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Disjunction(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")),
        )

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
            "MIT WITH AND",
            "MIT Apache-2.0",
            "MIT XOR Apache-2.0",
            "MIT and Apache-2.0",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
        ]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def _decision(self, text: str) -> str:
        return evaluate_expression(parse_expression(text), POLICY)[0]

    def test_single_license_decisions(self) -> None:
        self.assertEqual(self._decision("MIT"), "allow")
        self.assertEqual(self._decision("mpl-2.0"), "review")
        self.assertEqual(self._decision("AGPL-3.0-only"), "deny")
        self.assertEqual(self._decision("Unlisted-1.0"), "deny")

    def test_or_picks_most_lenient_and_picks_strictest(self) -> None:
        self.assertEqual(self._decision("AGPL-3.0-only OR MIT"), "allow")
        self.assertEqual(self._decision("MIT AND MPL-2.0"), "review")
        self.assertEqual(self._decision("MIT AND AGPL-3.0-only"), "deny")

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(self._decision("MIT OR Apache-2.0 AND AGPL-3.0-only"), "allow")
        self.assertEqual(self._decision("(MIT OR Apache-2.0) AND AGPL-3.0-only"), "deny")
        self.assertEqual(self._decision("(AGPL-3.0-only OR (MIT AND MPL-2.0)) AND Apache-2.0"), "review")

    def test_with_exception_matches_specific_entry_first(self) -> None:
        self.assertEqual(self._decision("GPL-2.0-only"), "deny")
        self.assertEqual(self._decision("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(self._decision("GPL-2.0-only WITH Other-exception"), "deny")
        self.assertEqual(self._decision("MIT WITH Some-exception"), "allow")

    def test_reasons_explain_decision(self) -> None:
        decision, reasons = evaluate_expression(parse_expression("MIT AND (MPL-2.0 AND LGPL-2.1-only)"), POLICY)
        self.assertEqual(decision, "review")
        self.assertEqual(
            reasons,
            ("MPL-2.0 requires copyleft review", "LGPL-2.1-only requires copyleft review"),
        )


class TestEvaluateInventory(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory([("requests", "Apache-2.0"), ("click", "BSD-3-Clause OR MIT")], POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow"])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_copyleft_requires_review(self) -> None:
        report = evaluate_inventory([("requests", "MIT"), ("certifi", "MPL-2.0")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")
        self.assertEqual(report.decisions[1].reasons, ("MPL-2.0 requires copyleft review",))

    def test_denied_and_malformed_components_fail(self) -> None:
        report = evaluate_inventory(
            [("ok", "MIT"), ("bad", "AGPL-3.0-only"), ("broken", "MIT XOR Apache-2.0"), ("cert", "MPL-2.0")],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        by_name = {d.name: d for d in report.decisions}
        self.assertEqual(by_name["ok"].decision, "allow")
        self.assertEqual(by_name["bad"].decision, "deny")
        self.assertEqual(by_name["bad"].reasons, ("AGPL-3.0-only is denylisted",))
        self.assertEqual(by_name["broken"].decision, "deny")
        self.assertTrue(by_name["broken"].reasons[0].startswith("invalid license expression"))
        self.assertEqual(by_name["cert"].decision, "review")


if __name__ == "__main__":
    unittest.main()
