import unittest

from repo_ready.license_gate_d26o8a_134 import (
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
    denylist=frozenset({"AGPL-3.0-only", "Apache-2.0 WITH Commons-Clause"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"}),
)


def decide(expression: str) -> Decision:
    return evaluate_expression(parse_expression(expression), POLICY)[0]


class TestParsing(unittest.TestCase):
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
        node = parse_expression("((MIT AND (Apache-2.0 OR GPL-3.0-only)) OR BSD-3-Clause)")
        self.assertEqual(
            node,
            Or(
                (
                    And((License("MIT"), Or((License("Apache-2.0"), License("GPL-3.0-only"))))),
                    License("BSD-3-Clause"),
                )
            ),
        )
        self.assertEqual(str(node), "MIT AND (Apache-2.0 OR GPL-3.0-only) OR BSD-3-Clause")

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_plus_and_license_ref_identifiers(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-Custom"),
            And((License("GPL-2.0+"), License("LicenseRef-Custom"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, expression: str) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(expression)

    def test_empty(self) -> None:
        self.assert_rejected("")
        self.assert_rejected("   ")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0")
        self.assert_rejected("MIT OR Apache-2.0)")
        self.assert_rejected("()")

    def test_dangling_operator(self) -> None:
        self.assert_rejected("MIT AND")
        self.assert_rejected("OR MIT")
        self.assert_rejected("MIT AND OR Apache-2.0")

    def test_missing_operator(self) -> None:
        self.assert_rejected("MIT Apache-2.0")

    def test_unknown_operators(self) -> None:
        self.assert_rejected("MIT & Apache-2.0")
        self.assert_rejected("MIT | Apache-2.0")
        self.assert_rejected("MIT and Apache-2.0")
        self.assert_rejected("MIT Or Apache-2.0")

    def test_bad_with_usage(self) -> None:
        self.assert_rejected("GPL-2.0-only WITH")
        self.assert_rejected("(MIT OR GPL-2.0-only) WITH Classpath-exception-2.0")
        self.assert_rejected("MIT WITH (Apache-2.0)")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluation(unittest.TestCase):
    def test_leaf_decisions(self) -> None:
        self.assertIs(decide("MIT"), Decision.ALLOW)
        self.assertIs(decide("GPL-3.0-only"), Decision.REVIEW)
        self.assertIs(decide("AGPL-3.0-only"), Decision.DENY)
        self.assertIs(decide("Unknown-1.0"), Decision.DENY)

    def test_and_takes_most_restrictive(self) -> None:
        self.assertIs(decide("MIT AND GPL-3.0-only"), Decision.REVIEW)
        self.assertIs(decide("MIT AND AGPL-3.0-only"), Decision.DENY)

    def test_or_takes_most_permissive(self) -> None:
        self.assertIs(decide("AGPL-3.0-only OR MIT"), Decision.ALLOW)
        self.assertIs(decide("AGPL-3.0-only OR GPL-3.0-only"), Decision.REVIEW)

    def test_precedence_changes_outcome(self) -> None:
        self.assertIs(decide("MIT OR AGPL-3.0-only AND Apache-2.0"), Decision.ALLOW)
        self.assertIs(decide("(MIT OR AGPL-3.0-only) AND AGPL-3.0-only"), Decision.DENY)
        self.assertIs(decide("(AGPL-3.0-only OR (MIT AND GPL-3.0-only)) AND Apache-2.0"), Decision.REVIEW)

    def test_with_exception_policies(self) -> None:
        self.assertIs(decide("GPL-2.0-only WITH Classpath-exception-2.0"), Decision.ALLOW)
        self.assertIs(decide("GPL-2.0-only WITH Other-exception"), Decision.REVIEW)
        self.assertIs(decide("Apache-2.0 WITH Commons-Clause"), Decision.DENY)
        self.assertIs(decide("AGPL-3.0-only WITH Classpath-exception-2.0"), Decision.DENY)

    def test_reasons_explain_decision(self) -> None:
        decision, reasons = evaluate_expression(parse_expression("MIT AND AGPL-3.0-only"), POLICY)
        self.assertIs(decision, Decision.DENY)
        self.assertEqual(reasons, ["AGPL-3.0-only is denylisted"])


class TestInventoryGate(unittest.TestCase):
    def test_passing_inventory(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "2.31.0", "Apache-2.0"),
                Component("dual", "1.0", "MIT OR GPL-3.0-only"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [Decision.ALLOW, Decision.ALLOW])

    def test_failing_inventory_has_per_component_decisions(self) -> None:
        components = [
            Component("ok", "1.0", "MIT"),
            Component("copyleft", "2.0", "LGPL-2.1-only"),
            Component("banned", "3.0", "AGPL-3.0-only"),
            Component("broken", "4.0", "MIT &&"),
        ]
        report = evaluate_inventory(components, POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(
            [(d.component.name, d.decision) for d in report.decisions],
            [
                ("ok", Decision.ALLOW),
                ("copyleft", Decision.REVIEW),
                ("banned", Decision.DENY),
                ("broken", Decision.DENY),
            ],
        )
        self.assertEqual([d.component.name for d in report.needs_review], ["copyleft"])
        self.assertEqual([d.component.name for d in report.denied], ["banned", "broken"])
        self.assertTrue(report.decisions[3].reasons[0].startswith("invalid license expression"))

    def test_review_only_inventory_does_not_pass(self) -> None:
        report = evaluate_inventory([Component("gpl", "1.0", "GPL-3.0-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.denied, ())

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
