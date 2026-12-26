import unittest

from repo_ready.license_gate_d25o6b_122 import (
    And,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    Or,
    evaluate_inventory,
    parse_expression,
    satisfies,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-or-later"}),
)


class TestParser(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((LicenseTerm("MIT"), And((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC))"),
            And(
                (
                    Or((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    Or((LicenseTerm("BSD-3-Clause"), LicenseTerm("ISC"))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT"))),
        )

    def test_or_later_and_license_ref(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-Custom"),
            And((LicenseTerm("GPL-2.0+"), LicenseTerm("LicenseRef-Custom"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, expression: str, fragment: str) -> None:
        with self.assertRaises(LicenseExpressionError) as ctx:
            parse_expression(expression)
        self.assertIn(fragment, str(ctx.exception))

    def test_malformed_expressions(self) -> None:
        cases = {
            "": "empty expression",
            "   ": "empty expression",
            "MIT AND": "expression ended",
            "OR MIT": "found 'OR'",
            "(MIT OR Apache-2.0": "expected ')'",
            "MIT OR Apache-2.0)": "unexpected ')'",
            "()": "found ')'",
            "MIT WITH": "expected exception identifier",
            "(MIT OR ISC) WITH Classpath-exception-2.0": "WITH must follow a license identifier",
            "MIT WITH A WITH B": "unexpected 'WITH'",
            "MIT & Apache-2.0": "unexpected character '&'",
            "GPL+2.0": "invalid license identifier",
        }
        for expression, fragment in cases.items():
            with self.subTest(expression=expression):
                self.assertRejected(expression, fragment)

    def test_unknown_operators(self) -> None:
        for expression in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT Apache-2.0"):
            with self.subTest(expression=expression):
                self.assertRejected(expression, "unknown operator")

    def test_error_is_value_error_with_position(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_expression("MIT XOR ISC")
        self.assertEqual(ctx.exception.position, 4)


class TestEvaluation(unittest.TestCase):
    def test_satisfies_respects_precedence(self) -> None:
        allowed = {"MIT"}
        self.assertTrue(satisfies("MIT OR Apache-2.0 AND GPL-3.0-only", allowed))
        self.assertFalse(satisfies("(MIT OR Apache-2.0) AND GPL-3.0-only", allowed))
        self.assertTrue(satisfies("(GPL-3.0-only OR (MIT AND (ISC OR MIT)))", allowed))

    def test_satisfies_is_case_insensitive(self) -> None:
        self.assertTrue(satisfies("mit AND apache-2.0", {"MIT", "Apache-2.0"}))

    def test_satisfies_raises_on_malformed(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            satisfies("MIT OR", {"MIT"})

    def test_or_picks_best_and_picks_worst(self) -> None:
        self.assertEqual(POLICY.evaluate("AGPL-3.0-only OR MIT"), ("allow", ("MIT is allowlisted",)))
        self.assertEqual(
            POLICY.evaluate("MIT AND GPL-2.0-only"), ("review", ("GPL-2.0-only requires copyleft review",))
        )
        self.assertEqual(POLICY.evaluate("MIT AND (SSPL-1.0 OR AGPL-3.0-only)")[0], "deny")

    def test_with_exception_matches_full_term_then_base_license(self) -> None:
        self.assertEqual(POLICY.evaluate("GPL-2.0-only WITH Classpath-exception-2.0")[0], "allow")
        self.assertEqual(POLICY.evaluate("GPL-2.0-only WITH Autoconf-exception-2.0")[0], "review")
        self.assertEqual(
            POLICY.evaluate("Unlisted-1.0 WITH Classpath-exception-2.0"),
            ("deny", ("Unlisted-1.0 WITH Classpath-exception-2.0 is not on the allowlist",)),
        )

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"MIT"}))
        self.assertEqual(policy.evaluate("MIT")[0], "deny")


class TestInventoryGate(unittest.TestCase):
    def test_gate_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.31.0", "license": "Apache-2.0"},
                {"name": "dual", "version": "1.0", "license": "MIT OR AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow"])

    def test_gate_reports_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1", "license": "MIT"},
                {"name": "copyleft", "version": "2", "license": "LGPL-2.1-or-later AND MIT"},
                {"name": "banned", "version": "3", "license": "SSPL-1.0"},
                {"name": "unknown", "version": "4", "license": "WTFPL"},
                {"name": "broken", "version": "5", "license": "MIT OR (Apache-2.0"},
                {"name": "missing", "version": "6"},
            ],
            POLICY,
        )
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(
            {name: d.decision for name, d in decisions.items()},
            {
                "ok": "allow",
                "copyleft": "review",
                "banned": "deny",
                "unknown": "deny",
                "broken": "deny",
                "missing": "deny",
            },
        )
        self.assertEqual(decisions["copyleft"].licenses, ("LGPL-2.1-or-later", "MIT"))
        self.assertEqual(decisions["banned"].reasons, ("SSPL-1.0 is denylisted",))
        self.assertEqual(decisions["unknown"].reasons, ("WTFPL is not on the allowlist",))
        self.assertIn("invalid license expression", decisions["broken"].reasons[0])
        self.assertEqual(decisions["missing"].reasons, ("no license declared",))
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertEqual(report.to_dict()["summary"], {"allow": 1, "review": 1, "deny": 4})

    def test_review_blocks_gate_without_failing(self) -> None:
        report = evaluate_inventory([{"name": "lib", "version": "1", "license": "GPL-2.0-only"}], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertEqual(evaluate_inventory([], POLICY).status, "pass")


if __name__ == "__main__":
    unittest.main()
