import unittest

from repo_ready.license_gate_d24a6_252 import (
    ALLOW,
    DENY,
    REVIEW,
    Component,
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
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denylist={"AGPL-3.0-only"},
    copyleft_review={"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"},
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Disjunction((LicenseTerm("MIT"), Conjunction((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (GPL-3.0-only))"),
            Conjunction(
                (
                    Disjunction((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    Disjunction((LicenseTerm("BSD-3-Clause"), LicenseTerm("GPL-3.0-only"))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Disjunction((LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT"))),
        )

    def test_syntax_errors(self) -> None:
        for expression in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT WITH",
            "MIT WITH AND",
            "(MIT) WITH Classpath-exception-2.0",
            "MIT and Apache-2.0",
        ):
            with self.subTest(expression=expression), self.assertRaises(LicenseExpressionError):
                parse_expression(expression)

    def test_unknown_operators(self) -> None:
        for expression in ("MIT & Apache-2.0", "MIT | Apache-2.0", "MIT XOR Apache-2.0", "NOT MIT", "MIT, BSD-3-Clause"):
            with self.subTest(expression=expression), self.assertRaises(LicenseExpressionError):
                parse_expression(expression)


class TestEvaluateExpression(unittest.TestCase):
    def test_term_decisions(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("GPL-3.0-only", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY).decision, DENY)
        self.assertEqual(evaluate_expression("Unknown-1.0", POLICY).reasons, ("Unknown-1.0: not on allowlist",))

    def test_precedence_changes_decision(self) -> None:
        # MIT OR (AGPL AND Apache) -> MIT is acceptable.
        self.assertEqual(evaluate_expression("MIT OR AGPL-3.0-only AND Apache-2.0", POLICY).decision, ALLOW)
        # (MIT OR AGPL) AND GPL -> needs review for GPL.
        self.assertEqual(evaluate_expression("(MIT OR AGPL-3.0-only) AND GPL-3.0-only", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_expression("MIT AND (AGPL-3.0-only OR (Unknown-1.0))", POLICY).decision, DENY)

    def test_and_collects_reasons_or_picks_best(self) -> None:
        evaluation = evaluate_expression("MIT AND GPL-3.0-only", POLICY)
        self.assertEqual(evaluation.reasons, ("MIT: allowlisted", "GPL-3.0-only: copyleft review required"))
        evaluation = evaluate_expression("GPL-3.0-only OR Apache-2.0", POLICY)
        self.assertEqual(evaluation.reasons, ("Apache-2.0: allowlisted",))

    def test_with_exception_decisions(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH Other-exception", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only WITH Classpath-exception-2.0", POLICY).decision, DENY)

    def test_denylisted_with_term(self) -> None:
        policy = LicensePolicy(allowlist={"Apache-2.0"}, denylist={"Apache-2.0 WITH Bad-exception"})
        self.assertEqual(evaluate_expression("Apache-2.0 WITH Bad-exception", policy).decision, DENY)
        self.assertEqual(evaluate_expression("Apache-2.0 WITH LLVM-exception", policy).decision, ALLOW)

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR OR Apache-2.0", POLICY)


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [Component("requests", "Apache-2.0"), {"name": "click", "license": "BSD-3-Clause OR GPL-3.0-only"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW])

    def test_policy_review(self) -> None:
        report = evaluate_inventory([Component("a", "MIT"), Component("b", "LGPL-2.1-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")
        self.assertEqual([item.name for item in report.by_decision(REVIEW)], ["b"])

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "MIT"),
                Component("copyleft", "GPL-3.0-only"),
                Component("denied", "AGPL-3.0-only"),
                Component("broken", "MIT AND (Apache-2.0"),
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertEqual(
            {item.name: item.decision for item in report.decisions},
            {"ok": ALLOW, "copyleft": REVIEW, "denied": DENY, "broken": DENY},
        )
        broken = report.decisions[3]
        self.assertTrue(broken.reasons[0].startswith("invalid license expression:"))

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
