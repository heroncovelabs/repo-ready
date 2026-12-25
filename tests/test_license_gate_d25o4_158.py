import unittest

from repo_ready.license_gate_d25o4_158 import (
    Conjunction,
    Disjunction,
    License,
    LicenseExpressionError,
    LicensePolicy,
    evaluate,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy.from_lists(
    allow=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only", "SSPL-1.0"],
    copyleft_review=["GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"],
)


def _decide(expression: str) -> str:
    return evaluate(parse_expression(expression), POLICY.decide)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT "), License("MIT"))
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only")
        expected = Disjunction(
            (License("MIT"), Conjunction((License("Apache-2.0"), License("GPL-3.0-only"))))
        )
        self.assertEqual(node, expected)

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (GPL-3.0-only)))")
        expected = Conjunction(
            (
                Disjunction((License("MIT"), License("Apache-2.0"))),
                Disjunction((License("BSD-3-Clause"), License("GPL-3.0-only"))),
            )
        )
        self.assertEqual(node, expected)
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR GPL-3.0-only)")

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            Disjunction((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_document_and_license_refs(self) -> None:
        node = parse_expression("DocumentRef-spdx:LicenseRef-Custom AND LicenseRef-Internal")
        self.assertEqual(
            node,
            Conjunction((License("DocumentRef-spdx:LicenseRef-Custom"), License("LicenseRef-Internal"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise_dedicated_error(self) -> None:
        for text in [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT Apache-2.0",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "MIT WITH AND",
            "GPL-2.0-only WITH Classpath-exception-2.0 WITH Foo",
        ]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ["MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT & Apache-2.0", "MIT, Apache-2.0", "MIT/BSD"]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluate(unittest.TestCase):
    def test_or_takes_most_lenient_and_takes_strictest(self) -> None:
        self.assertEqual(_decide("MIT OR AGPL-3.0-only"), "allow")
        self.assertEqual(_decide("MIT AND AGPL-3.0-only"), "deny")
        self.assertEqual(_decide("MIT AND GPL-3.0-only"), "review")

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(_decide("MIT OR SSPL-1.0 AND AGPL-3.0-only"), "allow")
        self.assertEqual(_decide("(MIT OR SSPL-1.0) AND AGPL-3.0-only"), "deny")
        self.assertEqual(_decide("AGPL-3.0-only AND (SSPL-1.0 OR (GPL-3.0-only AND MIT))"), "deny")
        self.assertEqual(_decide("Apache-2.0 AND (SSPL-1.0 OR (GPL-3.0-only AND MIT))"), "review")

    def test_with_exception_matches_specific_entry_first(self) -> None:
        self.assertEqual(_decide("GPL-2.0-only"), "review")
        self.assertEqual(_decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        # An exception without its own entry falls back to the bare license.
        self.assertEqual(_decide("GPL-3.0-only WITH GCC-exception-3.1"), "review")
        self.assertEqual(_decide("AGPL-3.0-only WITH Some-exception"), "deny")

    def test_unlisted_license_is_denied_and_matching_ignores_case(self) -> None:
        self.assertEqual(_decide("WTFPL"), "deny")
        self.assertEqual(_decide("mit OR apache-2.0"), "allow")


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "click", "license": "BSD-3-Clause OR GPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([c.decision for c in report.components], ["allow", "allow"])
        self.assertEqual(report.components[1].reasons, ("BSD-3-Clause: allow", "GPL-3.0-only: review"))

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "copyleft", "license": "LGPL-2.1-only"},
                {"name": "banned", "license": "MIT AND SSPL-1.0"},
                {"name": "unknown", "license": "WTFPL"},
                {"name": "broken", "license": "MIT XOR Apache-2.0"},
                {"name": "missing", "license": ""},
                {"name": "absent"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        decisions = {c.name: c.decision for c in report.components}
        self.assertEqual(
            decisions,
            {
                "ok": "allow",
                "copyleft": "review",
                "banned": "deny",
                "unknown": "deny",
                "broken": "deny",
                "missing": "deny",
                "absent": "deny",
            },
        )
        broken = report.components[4]
        self.assertTrue(broken.reasons[0].startswith("malformed expression:"))
        self.assertEqual(report.components[5].reasons, ("missing license expression",))

    def test_review_status_when_only_copyleft_flagged(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "GPL-3.0-only"}], POLICY
        )
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual(
            report.to_dict()["components"][1],
            {
                "name": "b",
                "expression": "GPL-3.0-only",
                "decision": "review",
                "reasons": ["GPL-3.0-only: review"],
            },
        )

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
