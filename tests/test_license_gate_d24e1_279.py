import unittest

from repo_ready.license_gate_d24e1_279 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpression,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate_expression,
    evaluate_inventory,
    license_alternatives,
    parse_expression,
)

POLICY = LicensePolicy(
    allow={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    deny={"AGPL-3.0-only", "SSPL-1.0"},
    copyleft_review={"GPL-2.0-only", "LGPL-2.1-or-later", "MPL-2.0"},
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-2.0-only"),
            OrExpression(
                (
                    LicenseTerm("MIT"),
                    AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("GPL-2.0-only"))),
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
            parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 AND MIT"),
            AndExpression(
                (
                    LicenseTerm("GPL-2.0-or-later", "Classpath-exception-2.0"),
                    LicenseTerm("MIT"),
                )
            ),
        )

    def test_identifier_forms(self) -> None:
        self.assertEqual(parse_expression(" GPL-2.0+ "), LicenseTerm("GPL-2.0+"))
        self.assertEqual(
            parse_expression("DocumentRef-spdx:LicenseRef-custom"),
            LicenseTerm("DocumentRef-spdx:LicenseRef-custom"),
        )

    def test_syntax_errors_raise_dedicated_error(self) -> None:
        malformed = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT OR OR Apache-2.0",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH AND",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT Apache-2.0",
        ]
        for text in malformed:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise_dedicated_error(self) -> None:
        for text in ["MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT / Apache-2.0",
                     "MIT, Apache-2.0", "(MIT XOR Apache-2.0)", "MIT & GPL-2.0-only"]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestEvaluation(unittest.TestCase):
    def test_alternatives_expand_and_over_or(self) -> None:
        alternatives = license_alternatives("(MIT OR Apache-2.0) AND (ISC OR Zlib)")
        self.assertEqual(
            [tuple(str(term) for term in alt) for alt in alternatives],
            [("MIT", "ISC"), ("MIT", "Zlib"), ("Apache-2.0", "ISC"), ("Apache-2.0", "Zlib")],
        )

    def test_precedence_changes_satisfiability(self) -> None:
        accepted = {"MIT"}
        self.assertTrue(evaluate_expression("MIT OR GPL-3.0-only AND Apache-2.0", accepted))
        self.assertFalse(evaluate_expression("(MIT OR GPL-3.0-only) AND Apache-2.0", accepted))

    def test_case_insensitive_and_exception_matching(self) -> None:
        self.assertTrue(evaluate_expression("mit", {"MIT"}))
        self.assertTrue(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", {"GPL-2.0-only"})
        )
        self.assertFalse(
            evaluate_expression("GPL-2.0-only", {"GPL-2.0-only WITH Classpath-exception-2.0"})
        )


class TestPolicyGate(unittest.TestCase):
    def test_all_allowed_inventory_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.31.0", "license": "Apache-2.0"},
                {"name": "dual", "license": "GPL-3.0-only OR MIT"},
                {"name": "jdk-lib", "license": "GPL-2.0-only WITH Classpath-exception-2.0"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.status for d in report.decisions], [ALLOW, ALLOW, ALLOW])
        self.assertEqual(report.decisions[1].chosen, ("MIT",))

    def test_per_component_decisions_and_failure(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT AND BSD-3-Clause"},
                {"name": "copyleft", "license": "MPL-2.0 AND MIT"},
                {"name": "denied", "license": "MIT AND AGPL-3.0-only"},
                {"name": "unlisted", "license": "WTFPL"},
                {"name": "broken", "license": "MIT XOR Apache-2.0"},
                {"name": "missing"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        statuses = {d.name: d.status for d in report.decisions}
        self.assertEqual(
            statuses,
            {
                "ok": ALLOW,
                "copyleft": REVIEW,
                "denied": DENY,
                "unlisted": DENY,
                "broken": DENY,
                "missing": DENY,
            },
        )
        reasons = {d.name: d.reasons for d in report.decisions}
        self.assertEqual(reasons["copyleft"], ("MPL-2.0 is copyleft and needs review",))
        self.assertEqual(reasons["denied"], ("AGPL-3.0-only is denylisted",))
        self.assertEqual(reasons["unlisted"], ("WTFPL is not allowlisted",))
        self.assertTrue(reasons["broken"][0].startswith("invalid expression:"))
        self.assertEqual(reasons["missing"], ("no license declared",))
        self.assertEqual([d.name for d in report.by_status(REVIEW)], ["copyleft"])

    def test_best_alternative_is_chosen(self) -> None:
        report = evaluate_inventory(
            [{"name": "lib", "license": "SSPL-1.0 OR (LGPL-2.1-or-later AND MIT)"}], POLICY
        )
        decision = report.decisions[0]
        self.assertEqual(decision.status, REVIEW)
        self.assertEqual(decision.chosen, ("LGPL-2.1-or-later", "MIT"))
        self.assertFalse(report.passed)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow={"MIT"}, deny={"mit"})
        report = evaluate_inventory([{"name": "x", "license": "MIT"}], policy)
        self.assertEqual(report.decisions[0].status, DENY)


if __name__ == "__main__":
    unittest.main()
