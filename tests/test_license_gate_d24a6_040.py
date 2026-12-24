import unittest

from repo_ready.license_gate_d24a6_040 import (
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
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only"}),
)


def decide(expression: str) -> str:
    return evaluate_expression(parse_expression(expression), POLICY)[0]


class TestParser(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression(" MIT "), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Disjunction((LicenseTerm("MIT"), Conjunction((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (GPL-2.0-only AND ISC))"),
            Conjunction(
                (
                    Disjunction((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    Disjunction(
                        (
                            LicenseTerm("BSD-3-Clause"),
                            Conjunction((LicenseTerm("GPL-2.0-only"), LicenseTerm("ISC"))),
                        )
                    ),
                )
            ),
        )

    def test_with_exception(self) -> None:
        parsed = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            parsed,
            Disjunction((LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT"))),
        )
        self.assertEqual(str(parsed), "GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")

    def test_syntax_errors(self) -> None:
        malformed = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT XOR Apache-2.0",
            "MIT and Apache-2.0",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT & Apache-2.0",
            "MIT WITH",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "MIT WITH AND",
            "MIT AND AND ISC",
        ]
        for expression in malformed:
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)


class TestEvaluation(unittest.TestCase):
    def test_or_picks_most_lenient_and_picks_strictest(self) -> None:
        self.assertEqual(decide("MIT OR AGPL-3.0-only"), "allow")
        self.assertEqual(decide("MIT AND AGPL-3.0-only"), "deny")
        self.assertEqual(decide("MIT AND GPL-2.0-only"), "review")

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(decide("MIT OR SSPL-1.0 AND Apache-2.0"), "allow")
        self.assertEqual(decide("(MIT OR SSPL-1.0) AND (GPL-3.0-or-later OR AGPL-3.0-only)"), "review")
        self.assertEqual(decide("(MIT OR SSPL-1.0) AND AGPL-3.0-only"), "deny")

    def test_with_exception_lookup(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(decide("GPL-2.0-only"), "review")
        self.assertEqual(decide("GPL-3.0-or-later WITH GCC-exception-3.1"), "review")
        self.assertEqual(decide("AGPL-3.0-only WITH Classpath-exception-2.0"), "deny")

    def test_unknown_license_is_denied(self) -> None:
        decision, reasons = evaluate_expression(parse_expression("WTFPL"), POLICY)
        self.assertEqual(decision, "deny")
        self.assertIn("not covered", reasons[0])

    def test_identifiers_match_case_insensitively(self) -> None:
        self.assertEqual(decide("mit AND apache-2.0"), "allow")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"mit"}))
        self.assertEqual(evaluate_expression(parse_expression("MIT"), policy)[0], "deny")


class TestInventoryGate(unittest.TestCase):
    def test_gate_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "jdk-lib", "license": "GPL-2.0-only WITH Classpath-exception-2.0"},
                {"name": "dual", "license": "MIT OR GPL-3.0-or-later"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.counts, {"allow": 3, "review": 0, "deny": 0})

    def test_gate_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "copyleft", "license": "LGPL-2.1-only"},
                {"name": "banned", "license": "MIT AND SSPL-1.0"},
                {"name": "broken", "license": "MIT XOR ISC"},
                {"name": "missing", "license": ""},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        decisions = {item.name: item for item in report.decisions}
        self.assertEqual(decisions["ok"].decision, "allow")
        self.assertEqual(decisions["copyleft"].decision, "review")
        self.assertEqual(decisions["banned"].decision, "deny")
        self.assertEqual(decisions["banned"].reasons, ("SSPL-1.0 is denylisted",))
        self.assertEqual(decisions["broken"].decision, "deny")
        self.assertIn("malformed expression", decisions["broken"].reasons[0])
        self.assertEqual(decisions["missing"].reasons, ("no license declared",))
        self.assertEqual(report.counts, {"allow": 1, "review": 1, "deny": 3})


if __name__ == "__main__":
    unittest.main()
