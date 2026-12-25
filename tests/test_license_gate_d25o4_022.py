import unittest

from repo_ready.license_gate_d25o4_022 import (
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

POLICY = LicensePolicy.from_lists(
    allow=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only"],
    copyleft_review=["GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"],
)


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT "), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            And((Or((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("((MIT AND (ISC OR 0BSD)) OR GPL-3.0-or-later)")
        self.assertEqual(
            node,
            Or(
                (
                    And((License("MIT"), Or((License("ISC"), License("0BSD"))))),
                    License("GPL-3.0-or-later"),
                )
            ),
        )
        self.assertEqual(str(node), "MIT AND (ISC OR 0BSD) OR GPL-3.0-or-later")

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("Apache-2.0 OR GPL-2.0-only WITH Classpath-exception-2.0"),
            Or((License("Apache-2.0"), License("GPL-2.0-only", "Classpath-exception-2.0"))),
        )

    def test_license_ref_and_plus(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-Custom AND GPL-2.0+"),
            And((License("LicenseRef-Custom"), License("GPL-2.0+"))),
        )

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
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "MIT WITH A WITH B",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
        ]
        for expression in malformed:
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operators(self) -> None:
        for expression in ["MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT Apache-2.0"]:
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(expression)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_single_decisions(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY), (ALLOW, ("mit: allowed",)))
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY)[0], DENY)
        self.assertEqual(evaluate_expression("GPL-3.0-only", POLICY)[0], REVIEW)

    def test_unlisted_license_fails_closed(self) -> None:
        self.assertEqual(
            evaluate_expression("WTFPL", POLICY), (DENY, ("WTFPL: not on allowlist",))
        )

    def test_or_picks_most_permissive(self) -> None:
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only OR MIT", POLICY), (ALLOW, ("MIT: allowed",))
        )

    def test_and_picks_most_restrictive(self) -> None:
        decision, reasons = evaluate_expression("MIT AND GPL-3.0-only", POLICY)
        self.assertEqual(decision, REVIEW)
        self.assertEqual(reasons, ("MIT: allowed", "GPL-3.0-only: requires copyleft review"))

    def test_precedence_changes_decision(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR AGPL-3.0-only AND Apache-2.0", POLICY)[0], ALLOW)
        self.assertEqual(
            evaluate_expression("(MIT OR AGPL-3.0-only) AND AGPL-3.0-only", POLICY)[0], DENY
        )

    def test_with_exception_listed_term_wins(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)[0], ALLOW
        )

    def test_with_exception_falls_back_to_license(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Autoconf-exception-2.0", POLICY),
            (REVIEW, ("GPL-2.0-only: requires copyleft review",)),
        )

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy.from_lists(allow=["MIT"], deny=["MIT"])
        self.assertEqual(evaluate_expression("MIT", policy)[0], DENY)

    def test_policy_entries_must_be_single_terms(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            LicensePolicy.from_lists(allow=["MIT OR Apache-2.0"])


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.32.0", "license": "Apache-2.0"},
                {"name": "click", "version": "8.1.7", "license": "BSD-3-Clause OR GPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW])

    def test_policy_review(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "2", "license": "LGPL-2.1-only"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "viral", "version": "2.0", "license": "MIT AND AGPL-3.0-only"},
                {"name": "broken", "version": "3.0", "license": "MIT XOR Apache-2.0"},
                {"name": "unlicensed", "version": "4.0"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)
        decisions = {item.name: item for item in report.decisions}
        self.assertEqual(decisions["ok"].decision, ALLOW)
        self.assertEqual(decisions["viral"].decision, DENY)
        self.assertIn("AGPL-3.0-only: on denylist", decisions["viral"].reasons)
        self.assertEqual(decisions["broken"].decision, DENY)
        self.assertIn("unknown operator 'XOR'", decisions["broken"].reasons[0])
        self.assertEqual(decisions["unlicensed"].decision, DENY)
        self.assertEqual(decisions["unlicensed"].reasons, ("missing license expression",))

    def test_empty_inventory_passes(self) -> None:
        self.assertEqual(evaluate_inventory([], POLICY).status, "pass")


if __name__ == "__main__":
    unittest.main()
