import unittest

from repo_ready.license_gate_d26o8b_134 import (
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
    exceptions={"LLVM-exception"},
)


def decide(text: str) -> str:
    return evaluate_expression(parse_expression(text), POLICY)[0]


class TestParser(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), And((License("ISC"), License("Zlib"))))),
                )
            ),
        )

    def test_with_binds_tighter_than_and(self) -> None:
        self.assertEqual(
            parse_expression("Apache-2.0 WITH LLVM-exception AND MIT"),
            And((License("Apache-2.0", "LLVM-exception"), License("MIT"))),
        )

    def test_lowercase_operators_and_plus_suffix(self) -> None:
        self.assertEqual(
            parse_expression("gpl-2.0+ or mit"),
            Or((License("gpl-2.0+"), License("mit"))),
        )

    def test_round_trip_rendering(self) -> None:
        text = "(MIT OR Apache-2.0 WITH LLVM-exception) AND BSD-3-Clause"
        self.assertEqual(str(parse_expression(text)), text)


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, text: str, message: str) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, message):
            parse_expression(text)

    def test_empty(self) -> None:
        self.assertRejected("   ", "empty")

    def test_unknown_operator(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")

    def test_mixed_case_operator(self) -> None:
        self.assertRejected("MIT And Apache-2.0", "unknown operator 'And'")

    def test_symbolic_operator(self) -> None:
        self.assertRejected("MIT & Apache-2.0", "unexpected character '&'")

    def test_unbalanced_parentheses(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0", "end of expression")
        self.assertRejected("MIT OR Apache-2.0)", "unbalanced")

    def test_dangling_operator(self) -> None:
        self.assertRejected("MIT AND", "end of expression")
        self.assertRejected("OR MIT", "expected license identifier")

    def test_with_requires_single_license(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0) WITH LLVM-exception", "WITH must follow")

    def test_with_requires_exception(self) -> None:
        self.assertRejected("Apache-2.0 WITH", "end of expression")
        self.assertRejected("Apache-2.0 WITH AND MIT", "expected exception identifier")

    def test_empty_parentheses(self) -> None:
        self.assertRejected("()", "expected license identifier")


class TestEvaluation(unittest.TestCase):
    def test_list_membership_is_case_insensitive(self) -> None:
        self.assertEqual(decide("mit"), "allow")
        self.assertEqual(decide("gpl-2.0-only"), "review")
        self.assertEqual(decide("AGPL-3.0-only"), "deny")

    def test_unknown_license_is_denied(self) -> None:
        decision, reason = evaluate_expression(parse_expression("WTFPL"), POLICY)
        self.assertEqual(decision, "deny")
        self.assertIn("not on any policy list", reason)

    def test_or_picks_most_permissive_and_and_most_restrictive(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), "allow")
        self.assertEqual(decide("MIT AND GPL-2.0-only"), "review")
        self.assertEqual(decide("MIT AND AGPL-3.0-only"), "deny")

    def test_nested_precedence_changes_decision(self) -> None:
        self.assertEqual(decide("MIT OR AGPL-3.0-only AND Apache-2.0"), "allow")
        self.assertEqual(decide("(MIT OR AGPL-3.0-only) AND SSPL-1.0"), "deny")
        self.assertEqual(decide("(GPL-3.0-or-later OR (MIT AND SSPL-1.0)) AND Apache-2.0"), "review")

    def test_with_exception_allowlisted_as_whole_term(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")

    def test_with_known_exception_uses_base_license(self) -> None:
        self.assertEqual(decide("Apache-2.0 WITH LLVM-exception"), "allow")

    def test_with_unknown_exception_is_denied(self) -> None:
        decision, reason = evaluate_expression(
            parse_expression("Apache-2.0 WITH Made-Up-exception"), POLICY
        )
        self.assertEqual(decision, "deny")
        self.assertIn("unknown license exception", reason)


class TestInventoryGate(unittest.TestCase):
    def test_gate_passes_when_all_components_allowed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "openjdk", "license": "GPL-2.0-only WITH Classpath-exception-2.0"},
                {"name": "dual", "license": "MIT OR GPL-3.0-or-later"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report.decisions], ["allow"] * 3)

    def test_gate_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "copyleft", "license": "LGPL-2.1-only"},
                {"name": "banned", "license": "SSPL-1.0"},
                {"name": "broken", "license": "MIT XOR BSD-3-Clause"},
                {"name": "missing"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(
            [(item.name, item.decision) for item in report.decisions],
            [
                ("ok", "allow"),
                ("copyleft", "review"),
                ("banned", "deny"),
                ("broken", "deny"),
                ("missing", "deny"),
            ],
        )
        self.assertEqual([item.name for item in report.needs_review], ["copyleft"])
        self.assertEqual([item.name for item in report.denied], ["banned", "broken", "missing"])
        self.assertIn("invalid license expression", report.decisions[3].reason)

    def test_review_alone_fails_the_gate(self) -> None:
        report = evaluate_inventory([{"name": "gpl", "license": "GPL-2.0-only"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.denied, ())


if __name__ == "__main__":
    unittest.main()
