import unittest

from repo_ready.license_gate_d25o6a_022 import (
    ALLOW,
    DENY,
    REVIEW,
    Component,
    Conjunction,
    Disjunction,
    License,
    LicenseExpressionError,
    LicensePolicy,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"}),
)


def decide(text: str) -> str:
    return evaluate_expression(parse_expression(text), POLICY)[0]


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Disjunction((License("MIT"), Conjunction((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (GPL-2.0-only AND MIT))"),
            Conjunction(
                (
                    Disjunction((License("MIT"), License("Apache-2.0"))),
                    Disjunction(
                        (License("BSD-3-Clause"), Conjunction((License("GPL-2.0-only"), License("MIT"))))
                    ),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 OR MIT"),
            Disjunction((License("GPL-2.0-or-later", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_syntax_errors(self) -> None:
        for text in (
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
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT and Apache-2.0",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT / Apache-2.0", "MIT | Apache-2.0", "MIT & Apache-2.0"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_single_license_decisions(self) -> None:
        self.assertEqual(decide("MIT"), ALLOW)
        self.assertEqual(decide("mit"), ALLOW)
        self.assertEqual(decide("GPL-3.0-only"), REVIEW)
        self.assertEqual(decide("AGPL-3.0-only"), DENY)
        self.assertEqual(decide("WTFPL"), DENY)

    def test_or_picks_most_permissive(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(decide("AGPL-3.0-only OR GPL-3.0-only"), REVIEW)

    def test_and_picks_most_restrictive(self) -> None:
        self.assertEqual(decide("MIT AND GPL-3.0-only"), REVIEW)
        self.assertEqual(decide("MIT AND SSPL-1.0"), DENY)

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(decide("MIT OR SSPL-1.0 AND Apache-2.0"), ALLOW)
        self.assertEqual(decide("(MIT OR SSPL-1.0) AND AGPL-3.0-only"), DENY)
        self.assertEqual(decide("SSPL-1.0 AND (GPL-3.0-only OR (MIT AND Apache-2.0))"), DENY)
        self.assertEqual(decide("BSD-3-Clause AND (GPL-3.0-only OR (MIT AND Apache-2.0))"), ALLOW)

    def test_with_exception_listed_verbatim_overrides_base(self) -> None:
        self.assertEqual(decide("GPL-2.0-only"), REVIEW)
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)

    def test_with_unlisted_exception_falls_back_to_base(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH LLVM-exception"), REVIEW)
        self.assertEqual(decide("Apache-2.0 WITH LLVM-exception"), ALLOW)

    def test_reason_names_deciding_license(self) -> None:
        decision, reason = evaluate_expression(parse_expression("MIT AND SSPL-1.0"), POLICY)
        self.assertEqual(decision, DENY)
        self.assertIn("SSPL-1.0", reason)


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "Apache-2.0"),
                Component("click", "BSD-3-Clause"),
                Component("dual", "GPL-3.0-only OR MIT"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW, ALLOW])

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "MIT"),
                Component("copyleft", "LGPL-2.1-only"),
                Component("network", "AGPL-3.0-only"),
                Component("unknown", "Unlicense-Custom"),
                Component("broken", "MIT XOR Apache-2.0"),
                Component("missing", None),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        decisions = {item.name: item.decision for item in report.decisions}
        self.assertEqual(
            decisions,
            {
                "ok": ALLOW,
                "copyleft": REVIEW,
                "network": DENY,
                "unknown": DENY,
                "broken": DENY,
                "missing": DENY,
            },
        )
        self.assertEqual([item.name for item in report.by_decision(REVIEW)], ["copyleft"])
        broken = next(item for item in report.decisions if item.name == "broken")
        self.assertIn("malformed license expression", broken.reason)

    def test_review_alone_fails_gate(self) -> None:
        report = evaluate_inventory([Component("lib", "GPL-2.0-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertIn("copyleft review", report.decisions[0].reason)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
