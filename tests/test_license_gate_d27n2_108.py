import unittest

from repo_ready.license_gate_d27n2_108 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicensePolicy,
    Or,
    SpdxExpressionError,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause"},
    denylist={"AGPL-3.0-only", "GPL-3.0-only"},
    copyleft_review={"LGPL-2.1-only", "MPL-2.0", "GPL-2.0-only"},
    allowed_exceptions={"Classpath-exception-2.0"},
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
        node = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))")
        self.assertEqual(
            node,
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), License("ISC"))),
                )
            ),
        )
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")

    def test_with_exception_binds_to_license(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_license_ref_and_plus_suffix(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-acme AND GPL-2.0+"),
            And((License("LicenseRef-acme"), License("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, expression: str, message: str) -> None:
        with self.assertRaisesRegex(SpdxExpressionError, message):
            parse_expression(expression)

    def test_empty(self) -> None:
        self.assertRejected("   ", "empty")

    def test_unbalanced_parentheses(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0", "missing '\\)'")
        self.assertRejected("MIT)", "unbalanced")

    def test_dangling_operators(self) -> None:
        self.assertRejected("MIT AND", "end of expression")
        self.assertRejected("OR MIT", "'OR'")
        self.assertRejected("MIT WITH", "exception identifier")
        self.assertRejected("()", "'\\)'")

    def test_unknown_operators(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assertRejected("MIT Apache-2.0", "unknown operator")
        self.assertRejected("MIT and Apache-2.0", "unknown operator 'and'")
        self.assertRejected("MIT & Apache-2.0", "unexpected character '&'")

    def test_with_requires_simple_license(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0) WITH Classpath-exception-2.0", "'WITH'")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SpdxExpressionError, ValueError))


class TestEvaluation(unittest.TestCase):
    def test_leaf_decisions(self) -> None:
        self.assertEqual(decide("MIT"), ALLOW)
        self.assertEqual(decide("mit"), ALLOW)
        self.assertEqual(decide("MPL-2.0"), REVIEW)
        self.assertEqual(decide("GPL-3.0-only"), DENY)
        self.assertEqual(decide("WTFPL"), DENY)

    def test_or_picks_least_severe(self) -> None:
        self.assertEqual(decide("GPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(decide("GPL-3.0-only OR MPL-2.0"), REVIEW)

    def test_and_picks_most_severe(self) -> None:
        self.assertEqual(decide("MIT AND MPL-2.0"), REVIEW)
        self.assertEqual(decide("MIT AND GPL-3.0-only"), DENY)

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(decide("MIT OR GPL-3.0-only AND Apache-2.0"), ALLOW)
        self.assertEqual(decide("(MIT OR GPL-3.0-only) AND AGPL-3.0-only"), DENY)
        self.assertEqual(decide("(MIT OR (GPL-3.0-only AND MPL-2.0)) AND LGPL-2.1-only"), REVIEW)

    def test_with_exceptions(self) -> None:
        verdict = evaluate_expression(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"), POLICY
        )
        self.assertEqual(verdict.decision, REVIEW)
        self.assertIn("Classpath-exception-2.0", verdict.reason)
        self.assertEqual(decide("MIT WITH Unknown-exception"), DENY)
        self.assertEqual(decide("GPL-3.0-only WITH Classpath-exception-2.0"), DENY)


class TestInventoryGate(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "left-pad", "version": "1.3.0", "license": "MIT"},
                {"name": "requests", "license": "Apache-2.0 OR GPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([c.decision for c in report.components], [ALLOW, ALLOW])
        self.assertEqual(report.components[0].version, "1.3.0")

    def test_policy_review(self) -> None:
        report = evaluate_inventory([{"name": "lib", "license": "MIT AND LGPL-2.1-only"}], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual(report.components[0].reason, "LGPL-2.1-only requires copyleft review")

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "BSD-3-Clause"},
                {"name": "viral", "license": "AGPL-3.0-only"},
                {"name": "mystery", "license": "Foo-1.0"},
                {"name": "broken", "license": "MIT OR"},
                {"name": "bare"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        decisions = {c.name: (c.decision, c.reason) for c in report.components}
        self.assertEqual(decisions["ok"], (ALLOW, "BSD-3-Clause is allowlisted"))
        self.assertEqual(decisions["viral"], (DENY, "AGPL-3.0-only is denylisted"))
        self.assertEqual(decisions["mystery"], (DENY, "Foo-1.0 is not on the allowlist"))
        self.assertEqual(decisions["broken"][0], DENY)
        self.assertTrue(decisions["broken"][1].startswith("invalid expression:"))
        self.assertEqual(decisions["bare"], (DENY, "no license declared"))


if __name__ == "__main__":
    unittest.main()
