import unittest

from repo_ready.license_gate_d25o1_129 import (
    Compound,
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


class ParseExpressionTest(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Compound("OR", (License("MIT"), Compound("AND", (License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            Compound(
                "AND",
                (
                    Compound("OR", (License("MIT"), License("Apache-2.0"))),
                    Compound("OR", (License("BSD-3-Clause"), Compound("AND", (License("ISC"), License("Zlib"))))),
                ),
            ),
        )

    def test_with_exception(self) -> None:
        expression = parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            expression,
            Compound("OR", (License("GPL-2.0-or-later", "Classpath-exception-2.0"), License("MIT"))),
        )
        self.assertEqual(str(expression), "GPL-2.0-or-later WITH Classpath-exception-2.0 OR MIT")

    def test_license_ref_and_or_later_suffix(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-Custom AND GPL-2.0+"),
            Compound("AND", (License("LicenseRef-Custom"), License("GPL-2.0+"))),
        )

    def test_syntax_errors_raise_dedicated_error(self) -> None:
        malformed = [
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
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT AND AND Apache-2.0",
        ]
        for text in malformed:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_rejected(self) -> None:
        for text in ["MIT XOR Apache-2.0", "MIT & Apache-2.0", "MIT | Apache-2.0", "MIT and Apache-2.0", "MIT, Apache-2.0"]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_error_is_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")


class EvaluateExpressionTest(unittest.TestCase):
    def decide(self, text: str) -> str:
        return evaluate_expression(text, POLICY).decision

    def test_or_picks_most_permissive(self) -> None:
        self.assertEqual(self.decide("AGPL-3.0-only OR MIT"), "allow")
        self.assertEqual(self.decide("AGPL-3.0-only OR MPL-2.0"), "review")

    def test_and_imposes_most_restrictive(self) -> None:
        self.assertEqual(self.decide("MIT AND MPL-2.0"), "review")
        self.assertEqual(self.decide("MIT AND AGPL-3.0-only"), "deny")

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(self.decide("MIT OR AGPL-3.0-only AND Apache-2.0"), "allow")
        self.assertEqual(self.decide("(MIT OR AGPL-3.0-only) AND LGPL-2.1-only"), "review")
        self.assertEqual(self.decide("MIT AND (AGPL-3.0-only OR (Apache-2.0 AND GPL-2.0-only))"), "deny")

    def test_with_exception_entry_overrides_base_license(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only"), "deny")
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")

    def test_with_unlisted_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(self.decide("MIT WITH Some-exception"), "allow")
        self.assertEqual(self.decide("GPL-2.0-only WITH GCC-exception-3.1"), "deny")

    def test_unlisted_license_fails_closed(self) -> None:
        verdict = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(verdict.decision, "deny")
        self.assertIn("not allowlisted", verdict.reason)

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(self.decide("mit"), "allow")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy.from_lists(allowlist=["MIT"], denylist=["MIT"])
        self.assertEqual(evaluate_expression("MIT", policy).decision, "deny")


class EvaluateInventoryTest(unittest.TestCase):
    def test_gate_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.31.0", "license": "Apache-2.0"},
                {"name": "click", "version": "8.1.7", "license": "BSD-3-Clause OR AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report.decisions], ["allow", "allow"])

    def test_gate_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "weak", "version": "2.0", "license": "MPL-2.0"},
                {"name": "strong", "version": "3.0", "license": "MIT AND AGPL-3.0-only"},
                {"name": "broken", "version": "4.0", "license": "MIT XOR Apache-2.0"},
                {"name": "missing", "version": "5.0"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        decisions = {item.name: (item.decision, item.reason) for item in report.decisions}
        self.assertEqual(decisions["ok"], ("allow", "MIT is allowlisted"))
        self.assertEqual(decisions["weak"], ("review", "MPL-2.0 requires copyleft review"))
        self.assertEqual(decisions["strong"], ("deny", "AGPL-3.0-only is denylisted"))
        self.assertEqual(decisions["broken"][0], "deny")
        self.assertIn("malformed license expression", decisions["broken"][1])
        self.assertEqual(decisions["missing"], ("deny", "no license expression declared"))
        self.assertEqual([item.name for item in report.with_decision("deny")], ["strong", "broken", "missing"])

    def test_review_only_does_not_pass(self) -> None:
        report = evaluate_inventory([{"name": "lib", "version": "1", "license": "LGPL-2.1-only"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(len(report.with_decision("review")), 1)


if __name__ == "__main__":
    unittest.main()
