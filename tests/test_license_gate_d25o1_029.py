import unittest

from repo_ready.license_gate_d25o1_029 import (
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

POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denylist={"AGPL-3.0-only", "SSPL-1.0"},
    copyleft_review={"GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only"},
)


def decide(expression: str) -> str:
    return evaluate_expression(parse_expression(expression), POLICY)[0]


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT "), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 OR BSD-3-Clause"),
            Or(And(License("MIT"), License("Apache-2.0")), License("BSD-3-Clause")),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC))"),
            And(
                Or(License("MIT"), License("Apache-2.0")),
                Or(License("BSD-3-Clause"), License("ISC")),
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")),
        )

    def test_or_later_and_license_ref(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-Internal"),
            And(License("GPL-2.0+"), License("LicenseRef-Internal")),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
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
            "MIT WITH (Classpath-exception-2.0)",
            "GPL-2.0-only WITH Classpath-exception-2.0+",
            "MIT AND AND Apache-2.0",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operators_raise(self) -> None:
        for expression in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT & Apache-2.0", "MIT | ISC"):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluation(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(decide("MIT"), ALLOW)
        self.assertEqual(decide("mit"), ALLOW)
        self.assertEqual(decide("GPL-2.0-only"), REVIEW)
        self.assertEqual(decide("AGPL-3.0-only"), DENY)
        self.assertEqual(decide("WTFPL"), DENY)

    def test_or_picks_least_restrictive(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(decide("AGPL-3.0-only OR GPL-2.0-only"), REVIEW)

    def test_and_imposes_most_restrictive(self) -> None:
        self.assertEqual(decide("MIT AND GPL-2.0-only"), REVIEW)
        self.assertEqual(decide("MIT AND SSPL-1.0"), DENY)

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(decide("MIT OR SSPL-1.0 AND Apache-2.0"), ALLOW)
        self.assertEqual(decide("(MIT OR SSPL-1.0) AND AGPL-3.0-only"), DENY)
        self.assertEqual(decide("SSPL-1.0 AND (MIT OR Apache-2.0)"), DENY)
        self.assertEqual(decide("SSPL-1.0 AND MIT OR Apache-2.0"), ALLOW)

    def test_with_exception_can_be_allowlisted(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(decide("GPL-2.0-only WITH GCC-exception-3.1"), REVIEW)
        self.assertEqual(decide("AGPL-3.0-only WITH Classpath-exception-2.0"), DENY)
        self.assertEqual(decide("Apache-2.0 WITH LLVM-exception"), ALLOW)

    def test_reasons_explain_decision(self) -> None:
        decision, reasons = evaluate_expression(parse_expression("MIT AND SSPL-1.0"), POLICY)
        self.assertEqual(decision, DENY)
        self.assertEqual(reasons, ("SSPL-1.0 is denylisted",))


class TestInventoryGate(unittest.TestCase):
    def test_passing_inventory(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.31.0", "license": "Apache-2.0"},
                {"name": "click", "version": "8.1.7", "license": "BSD-3-Clause OR MIT"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])

    def test_failing_inventory_has_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "weak", "version": "2.0", "license": "LGPL-2.1-only"},
                {"name": "bad", "version": "3.0", "license": "AGPL-3.0-only"},
                {"name": "broken", "version": "4.0", "license": "MIT XOR ISC"},
                {"name": "missing", "version": "5.0"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["ok"].decision, ALLOW)
        self.assertEqual(decisions["weak"].decision, REVIEW)
        self.assertEqual(decisions["weak"].reasons, ("LGPL-2.1-only is copyleft and needs review",))
        self.assertEqual(decisions["bad"].decision, DENY)
        self.assertEqual(decisions["broken"].decision, DENY)
        self.assertTrue(decisions["broken"].reasons[0].startswith("invalid license expression"))
        self.assertEqual(decisions["missing"].decision, DENY)

    def test_review_blocks_pass(self) -> None:
        report = evaluate_inventory(
            [{"name": "gpl", "version": "1.0", "license": "GPL-3.0-or-later"}], POLICY
        )
        self.assertEqual(report.status, REVIEW)
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
