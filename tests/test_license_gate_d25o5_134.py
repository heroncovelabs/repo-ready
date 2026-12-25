import unittest

from repo_ready.license_gate_d25o5_134 import (
    And,
    Component,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy.from_lists(
    allowlist=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denylist=["AGPL-3.0-only", "SSPL-1.0"],
    copyleft_review=["GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only"],
)


def verdict(expression: str) -> str:
    return evaluate_expression(parse_expression(expression), POLICY)[0]


class ParseTest(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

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
        node = parse_expression("((MIT AND (Apache-2.0 OR BSD-3-Clause)) OR ISC)")
        self.assertEqual(
            node,
            Or(
                (
                    And((License("MIT"), Or((License("Apache-2.0"), License("BSD-3-Clause"))))),
                    License("ISC"),
                )
            ),
        )
        self.assertEqual(str(node), "MIT AND (Apache-2.0 OR BSD-3-Clause) OR ISC")

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_or_later_and_license_ref_identifiers(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND DocumentRef-spdx:LicenseRef-custom"),
            And((License("GPL-2.0+"), License("DocumentRef-spdx:LicenseRef-custom"))),
        )


class SyntaxErrorTest(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for expression in (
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
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT WITH A WITH B",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operators_raise(self) -> None:
        for expression in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT & Apache-2.0", "MIT, Apache-2.0"):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_error_reports_position(self) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression("MIT | Apache-2.0")
        self.assertEqual(caught.exception.position, 4)
        self.assertIsInstance(caught.exception, ValueError)


class EvaluateTest(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(verdict("MIT"), "allow")
        self.assertEqual(verdict("mit"), "allow")
        self.assertEqual(verdict("GPL-3.0-or-later"), "review")
        self.assertEqual(verdict("AGPL-3.0-only"), "deny")

    def test_unknown_license_fails_closed(self) -> None:
        self.assertEqual(verdict("LicenseRef-mystery"), "deny")

    def test_or_picks_best_and_and_picks_worst(self) -> None:
        self.assertEqual(verdict("MIT OR AGPL-3.0-only"), "allow")
        self.assertEqual(verdict("MIT AND AGPL-3.0-only"), "deny")
        self.assertEqual(verdict("MIT AND GPL-2.0-only"), "review")

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(verdict("MIT OR SSPL-1.0 AND Apache-2.0"), "allow")
        self.assertEqual(verdict("(MIT OR SSPL-1.0) AND Apache-2.0"), "allow")
        self.assertEqual(verdict("MIT AND SSPL-1.0 OR GPL-2.0-only"), "review")
        self.assertEqual(verdict("MIT AND (SSPL-1.0 OR GPL-2.0-only)"), "review")
        self.assertEqual(verdict("(MIT OR GPL-2.0-only) AND (SSPL-1.0 OR AGPL-3.0-only)"), "deny")

    def test_with_exception_matches_full_term_first(self) -> None:
        self.assertEqual(verdict("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(verdict("GPL-2.0-only"), "review")

    def test_with_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(verdict("GPL-3.0-or-later WITH GCC-exception-3.1"), "review")
        self.assertEqual(verdict("AGPL-3.0-only WITH Classpath-exception-2.0"), "deny")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy.from_lists(allowlist=["MIT"], denylist=["MIT"])
        result, reasons = evaluate_expression(parse_expression("MIT"), policy)
        self.assertEqual(result, "deny")
        self.assertEqual(reasons, ("MIT: MIT is on the denylist",))


class InventoryTest(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [Component("requests", "Apache-2.0"), Component("click", "BSD-3-Clause OR MIT")],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.verdict, "allow")
        self.assertEqual([d.verdict for d in report.decisions], ["allow", "allow"])

    def test_policy_review_does_not_block(self) -> None:
        report = evaluate_inventory(
            [Component("requests", "Apache-2.0"), Component("readline", "GPL-3.0-or-later")],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.verdict, "review")
        self.assertEqual([d.name for d in report.by_verdict("review")], ["readline"])

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "Apache-2.0"),
                Component("mongo", "SSPL-1.0 AND MIT"),
                Component("odd", "MIT XOR Apache-2.0"),
                Component("mystery", "LicenseRef-mystery"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.verdict, "deny")
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["requests"].verdict, "allow")
        self.assertEqual(decisions["mongo"].verdict, "deny")
        self.assertEqual(
            decisions["mongo"].reasons,
            ("SSPL-1.0: SSPL-1.0 is on the denylist", "MIT: MIT is on the allowlist"),
        )
        self.assertEqual(decisions["odd"].verdict, "deny")
        self.assertTrue(decisions["odd"].reasons[0].startswith("malformed license expression"))
        self.assertEqual(decisions["mystery"].reasons, ("LicenseRef-mystery: not covered by the policy",))

    def test_empty_inventory_passes(self) -> None:
        report = evaluate_inventory([], POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(report.decisions, ())


if __name__ == "__main__":
    unittest.main()
