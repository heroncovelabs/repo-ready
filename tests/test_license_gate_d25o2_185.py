import unittest

from repo_ready.license_gate_d25o2_185 import (
    And,
    Component,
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
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only"}),
    allowed_exceptions=frozenset({"LLVM-exception"}),
)


def decide(text: str) -> Decision:
    return evaluate_expression(parse_expression(text), POLICY)[0]


class ParseTests(unittest.TestCase):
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
        node = parse_expression("((MIT AND (Apache-2.0 OR GPL-2.0-only)) OR ISC)")
        self.assertEqual(
            node,
            Or(
                (
                    And((License("MIT"), Or((License("Apache-2.0"), License("GPL-2.0-only"))))),
                    License("ISC"),
                )
            ),
        )
        self.assertEqual(str(node), "MIT AND (Apache-2.0 OR GPL-2.0-only) OR ISC")

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("Apache-2.0 WITH LLVM-exception OR MIT"),
            Or((License("Apache-2.0", "LLVM-exception"), License("MIT"))),
        )

    def test_plus_and_license_ref(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-Custom"),
            And((License("GPL-2.0+"), License("LicenseRef-Custom"))),
        )


class SyntaxErrorTests(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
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
            "(MIT OR ISC) WITH LLVM-exception",
            "MIT & ISC",
            "MIT, ISC",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ("MIT XOR ISC", "MIT and ISC", "MIT or ISC", "MIT with LLVM-exception"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_excessive_nesting_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("(" * 100 + "MIT" + ")" * 100)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class EvaluateTests(unittest.TestCase):
    def test_leaf_decisions(self) -> None:
        self.assertIs(decide("MIT"), Decision.ALLOW)
        self.assertIs(decide("mit"), Decision.ALLOW)
        self.assertIs(decide("GPL-2.0-only"), Decision.REVIEW)
        self.assertIs(decide("AGPL-3.0-only"), Decision.DENY)
        self.assertIs(decide("Unknown-1.0"), Decision.DENY)

    def test_and_takes_strictest(self) -> None:
        self.assertIs(decide("MIT AND GPL-2.0-only"), Decision.REVIEW)
        self.assertIs(decide("MIT AND AGPL-3.0-only"), Decision.DENY)

    def test_or_takes_most_permissive(self) -> None:
        self.assertIs(decide("AGPL-3.0-only OR MIT"), Decision.ALLOW)
        self.assertIs(decide("AGPL-3.0-only OR GPL-3.0-or-later"), Decision.REVIEW)

    def test_precedence_affects_outcome(self) -> None:
        self.assertIs(decide("MIT OR AGPL-3.0-only AND Apache-2.0"), Decision.ALLOW)
        self.assertIs(decide("(MIT OR AGPL-3.0-only) AND AGPL-3.0-only"), Decision.DENY)
        self.assertIs(decide("(AGPL-3.0-only OR (GPL-2.0-only AND MIT)) AND Apache-2.0"), Decision.REVIEW)

    def test_with_exceptions(self) -> None:
        self.assertIs(decide("Apache-2.0 WITH LLVM-exception"), Decision.ALLOW)
        self.assertIs(decide("GPL-2.0-only WITH Classpath-exception-2.0"), Decision.ALLOW)
        self.assertIs(decide("MIT WITH Unknown-exception"), Decision.DENY)
        self.assertIs(decide("AGPL-3.0-only WITH LLVM-exception"), Decision.DENY)
        self.assertIs(decide("GPL-2.0-only WITH LLVM-exception"), Decision.REVIEW)


class InventoryTests(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "2.31.0", "Apache-2.0"),
                {"name": "click", "version": "8.1.7", "license": "BSD-3-Clause OR MIT"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([d.decision for d in report.decisions], [Decision.ALLOW, Decision.ALLOW])

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "1.0", "MIT"),
                Component("copyleft", "2.0", "LGPL-2.1-only"),
                Component("banned", "3.0", "AGPL-3.0-only"),
                Component("broken", "4.0", "MIT AND (ISC"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        by_name = {d.component.name: d for d in report.decisions}
        self.assertIs(by_name["ok"].decision, Decision.ALLOW)
        self.assertIs(by_name["copyleft"].decision, Decision.REVIEW)
        self.assertIn("review", by_name["copyleft"].reason)
        self.assertIs(by_name["banned"].decision, Decision.DENY)
        self.assertIn("denylisted", by_name["banned"].reason)
        self.assertIs(by_name["broken"].decision, Decision.DENY)
        self.assertIn("malformed", by_name["broken"].reason)
        self.assertEqual([d.component.name for d in report.denied], ["banned", "broken"])
        self.assertEqual([d.component.name for d in report.needs_review], ["copyleft"])

    def test_review_status_without_denials(self) -> None:
        report = evaluate_inventory([Component("gpl", "1.0", "GPL-3.0-or-later")], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)

    def test_missing_license_fails_closed(self) -> None:
        report = evaluate_inventory([{"name": "mystery", "version": "0.1"}], POLICY)
        self.assertIs(report.decisions[0].decision, Decision.DENY)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
