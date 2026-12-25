import unittest

from repo_ready.license_gate_d25o3_098 import (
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
    allow={"MIT", "Apache-2.0", "BSD-3-Clause"},
    deny={"AGPL-3.0-only", "SSPL-1.0"},
    copyleft_review={"GPL-2.0-only", "LGPL-2.1-only"},
    permitted_exceptions={"Classpath-exception-2.0"},
)


def decide(expression: str) -> str:
    return evaluate_expression(parse_expression(expression), POLICY).decision


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))")
        self.assertEqual(
            node,
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), And((License("ISC"), License("Zlib"))))),
                )
            ),
        )
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC AND Zlib)")

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_license_ref_and_plus_suffix(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-Custom AND GPL-2.0+"),
            And((License("LicenseRef-Custom"), License("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, expression: str) -> LicenseExpressionError:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression(expression)
        return context.exception

    def test_malformed_expressions(self) -> None:
        for expression in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT)",
            "()",
            "MIT AND AND Apache-2.0",
            "MIT WITH",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "MIT WITH A WITH B",
        ):
            with self.subTest(expression=expression):
                self.assert_rejected(expression)

    def test_unknown_operators(self) -> None:
        for expression in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT & Apache-2.0", "MIT/Apache-2.0"):
            with self.subTest(expression=expression):
                self.assert_rejected(expression)

    def test_error_reports_position(self) -> None:
        error = self.assert_rejected("MIT XOR Apache-2.0")
        self.assertEqual(error.position, 4)
        self.assertIn("unknown operator 'XOR'", str(error))


class TestEvaluation(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(decide("MIT"), "allow")
        self.assertEqual(decide("GPL-2.0-only"), "review")
        self.assertEqual(decide("AGPL-3.0-only"), "deny")
        self.assertEqual(decide("WTFPL"), "deny")  # unknown fails closed

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(decide("mit"), "allow")

    def test_or_picks_best_and_picks_worst(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), "allow")
        self.assertEqual(decide("MIT AND GPL-2.0-only"), "review")
        self.assertEqual(decide("MIT AND AGPL-3.0-only"), "deny")

    def test_nested_precedence_changes_outcome(self) -> None:
        # Without parentheses: MIT OR (Apache-2.0 AND AGPL) -> MIT is allowed.
        self.assertEqual(decide("MIT OR Apache-2.0 AND AGPL-3.0-only"), "allow")
        # With parentheses: (MIT OR Apache-2.0) AND AGPL -> AGPL is mandatory.
        self.assertEqual(decide("(MIT OR Apache-2.0) AND AGPL-3.0-only"), "deny")
        self.assertEqual(decide("(SSPL-1.0 OR (MIT AND (GPL-2.0-only OR BSD-3-Clause)))"), "allow")

    def test_with_exceptions(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(decide("GPL-2.0-only WITH Unknown-exception"), "review")
        self.assertEqual(decide("AGPL-3.0-only WITH Classpath-exception-2.0"), "deny")

    def test_exact_with_term_lists(self) -> None:
        policy = LicensePolicy(
            allow={"LGPL-2.1-only WITH LLVM-exception"},
            deny={"MIT WITH Bad-exception"},
            copyleft_review={"LGPL-2.1-only"},
        )
        allowed = evaluate_expression(parse_expression("LGPL-2.1-only WITH LLVM-exception"), policy)
        denied = evaluate_expression(parse_expression("MIT WITH Bad-exception"), policy)
        self.assertEqual(allowed.decision, "allow")
        self.assertEqual(denied.decision, "deny")

    def test_and_collects_reasons(self) -> None:
        result = evaluate_expression(parse_expression("MIT AND GPL-2.0-only"), POLICY)
        self.assertEqual(result.reasons, ("MIT: allowlisted", "GPL-2.0-only: copyleft, requires review"))


class TestInventoryGate(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "dual", "license": "MIT OR GPL-2.0-only"},
                {"name": "jdk-lib", "license": "GPL-2.0-only WITH Classpath-exception-2.0"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([item.decision for item in report.decisions], ["allow"] * 3)

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "copyleft", "license": "LGPL-2.1-only"},
                {"name": "banned", "license": "MIT AND SSPL-1.0"},
                {"name": "broken", "license": "MIT OR"},
                {"name": "unlicensed"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        decisions = {item.name: item for item in report.decisions}
        self.assertEqual(decisions["ok"].decision, "allow")
        self.assertEqual(decisions["copyleft"].decision, "review")
        self.assertEqual(decisions["banned"].decision, "deny")
        self.assertIn("SSPL-1.0: denylisted", decisions["banned"].reasons)
        self.assertEqual(decisions["broken"].decision, "deny")
        self.assertTrue(decisions["broken"].reasons[0].startswith("invalid SPDX expression"))
        self.assertEqual(decisions["unlicensed"].reasons, ("missing license expression",))
        self.assertEqual([item.name for item in report.by_decision("deny")], ["banned", "broken", "unlicensed"])

    def test_review_status(self) -> None:
        report = evaluate_inventory([{"name": "gpl", "license": "GPL-2.0-only"}], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
