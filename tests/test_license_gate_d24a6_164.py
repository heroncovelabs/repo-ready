import unittest

from repo_ready.license_gate_d24a6_164 import (
    And,
    Decision,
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
    denylist={"AGPL-3.0-only", "GPL-2.0-only"},
    copyleft_review={"LGPL-2.1-only", "MPL-2.0"},
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR MPL-2.0))"),
            And(
                Or(License("MIT"), License("Apache-2.0")),
                Or(License("BSD-3-Clause"), License("MPL-2.0")),
            ),
        )

    def test_with_exception_binds_tighter_than_and(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT"),
            And(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")),
        )

    def test_lowercase_operators_accepted(self) -> None:
        self.assertEqual(parse_expression("MIT or Apache-2.0"), Or(License("MIT"), License("Apache-2.0")))

    def test_syntax_errors_raise_dedicated_error(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT XOR Apache-2.0",
            "MIT Or Apache-2.0",
            "MIT & Apache-2.0",
            "MIT WITH",
            "MIT WITH AND",
            "(MIT) WITH Classpath-exception-2.0",
            "MIT Apache-2.0",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestEvaluation(unittest.TestCase):
    def test_or_picks_best_and_and_picks_worst(self) -> None:
        self.assertIs(evaluate_expression("GPL-2.0-only OR MIT", POLICY), Decision.ALLOW)
        self.assertIs(evaluate_expression("MIT AND MPL-2.0", POLICY), Decision.REVIEW)
        self.assertIs(evaluate_expression("MIT AND GPL-2.0-only", POLICY), Decision.DENY)

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertIs(evaluate_expression("MIT OR AGPL-3.0-only AND MPL-2.0", POLICY), Decision.ALLOW)
        self.assertIs(evaluate_expression("(MIT OR AGPL-3.0-only) AND MPL-2.0", POLICY), Decision.REVIEW)
        self.assertIs(
            evaluate_expression("(AGPL-3.0-only OR (MPL-2.0 AND (MIT OR GPL-2.0-only)))", POLICY),
            Decision.REVIEW,
        )

    def test_with_exception_overrides_base_license(self) -> None:
        self.assertIs(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY), Decision.ALLOW)
        self.assertIs(evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", POLICY), Decision.DENY)
        self.assertIs(evaluate_expression("MPL-2.0 WITH Some-exception", POLICY), Decision.REVIEW)

    def test_matching_is_case_insensitive(self) -> None:
        self.assertIs(evaluate_expression("mit AND apache-2.0", POLICY), Decision.ALLOW)

    def test_denylist_wins_and_unknown_is_denied(self) -> None:
        policy = LicensePolicy(allowlist={"MIT"}, denylist={"MIT"})
        self.assertIs(evaluate_expression("MIT", policy), Decision.DENY)
        self.assertIs(evaluate_expression("Unlisted-1.0", POLICY), Decision.DENY)


class TestInventoryGate(unittest.TestCase):
    def test_gate_passes_when_all_allowed(self) -> None:
        result = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "Apache-2.0 OR GPL-2.0-only"}],
            POLICY,
        )
        self.assertTrue(result.passed)
        self.assertEqual([item.decision for item in result.decisions], [Decision.ALLOW, Decision.ALLOW])
        self.assertEqual(result.decisions[1].reason, "allowed: Apache-2.0")

    def test_gate_fails_with_per_component_decisions(self) -> None:
        result = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "copyleft", "license": "LGPL-2.1-only AND MIT"},
                {"name": "blocked", "license": "AGPL-3.0-only AND GPL-2.0-only"},
                {"name": "broken", "license": "MIT AND (Apache-2.0"},
                {"name": "missing"},
            ],
            POLICY,
        )
        self.assertFalse(result.passed)
        decisions = {item.name: item for item in result.decisions}
        self.assertIs(decisions["ok"].decision, Decision.ALLOW)
        self.assertIs(decisions["copyleft"].decision, Decision.REVIEW)
        self.assertEqual(decisions["copyleft"].reason, "copyleft review required: LGPL-2.1-only")
        self.assertIs(decisions["blocked"].decision, Decision.DENY)
        self.assertEqual(decisions["blocked"].reason, "denied or not allowlisted: AGPL-3.0-only, GPL-2.0-only")
        self.assertIs(decisions["broken"].decision, Decision.DENY)
        self.assertTrue(decisions["broken"].reason.startswith("malformed expression:"))
        self.assertIs(decisions["missing"].decision, Decision.DENY)
        self.assertEqual(
            [item.name for item in result.by_decision(Decision.DENY)], ["blocked", "broken", "missing"]
        )

    def test_review_alone_fails_gate(self) -> None:
        result = evaluate_inventory([{"name": "lib", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(result.passed)


if __name__ == "__main__":
    unittest.main()
