import unittest

from repo_ready.license_gate_d25o2_085 import (
    ALLOW,
    DENY,
    FAIL,
    PASS,
    REVIEW,
    AndExpression,
    License,
    LicenseExpressionError,
    LicensePolicy,
    OrExpression,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    deny={"AGPL-3.0-only"},
    copyleft_review={"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"},
)


def _decide(text):
    return evaluate_expression(parse_expression(text), POLICY)


class TestParsing(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpression(
                (License("MIT"), AndExpression((License("Apache-2.0"), License("BSD-3-Clause"))))
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (GPL-2.0-only))"),
            AndExpression(
                (
                    OrExpression((License("MIT"), License("Apache-2.0"))),
                    OrExpression((License("BSD-3-Clause"), License("GPL-2.0-only"))),
                )
            ),
        )

    def test_with_binds_tighter_than_and(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT"),
            AndExpression((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_plus_and_license_refs(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ OR DocumentRef-spdx:LicenseRef-Custom"),
            OrExpression((License("GPL-2.0+"), License("DocumentRef-spdx:LicenseRef-Custom"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, text, fragment):
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression(text)
        self.assertIn(fragment, str(caught.exception))
        return caught.exception

    def test_empty_expression(self) -> None:
        self.assertRejected("   ", "unexpected end of expression")

    def test_unbalanced_parentheses(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0", "expected ')'")
        self.assertRejected("MIT OR Apache-2.0)", "unexpected ')'")

    def test_dangling_operator(self) -> None:
        self.assertRejected("MIT AND", "expected license identifier")
        self.assertRejected("OR MIT", "unexpected 'OR'")

    def test_unknown_operators(self) -> None:
        error = self.assertRejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assertEqual(error.position, 4)
        self.assertRejected("MIT and Apache-2.0", "unknown operator 'and'")

    def test_invalid_character(self) -> None:
        self.assertRejected("MIT & Apache-2.0", "unexpected character '&'")

    def test_malformed_with(self) -> None:
        self.assertRejected("GPL-2.0-only WITH", "expected exception identifier")
        self.assertRejected("(MIT OR GPL-2.0-only) WITH Foo-exception", "unexpected 'WITH'")
        self.assertRejected("GPL-2.0-only WITH Foo+", "cannot use '+'")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_expression(None)


class TestEvaluation(unittest.TestCase):
    def test_or_picks_most_permissive(self) -> None:
        verdict = _decide("AGPL-3.0-only OR MIT")
        self.assertEqual(verdict.decision, ALLOW)
        self.assertEqual(verdict.reasons, ("MIT is allowlisted",))

    def test_and_picks_most_restrictive(self) -> None:
        verdict = _decide("MIT AND GPL-3.0-only")
        self.assertEqual(verdict.decision, REVIEW)
        self.assertEqual(verdict.reasons, ("GPL-3.0-only requires copyleft review",))

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(_decide("MIT OR AGPL-3.0-only AND Apache-2.0").decision, ALLOW)
        self.assertEqual(_decide("(MIT OR AGPL-3.0-only) AND Apache-2.0").decision, ALLOW)
        self.assertEqual(_decide("AGPL-3.0-only AND (MIT OR Apache-2.0)").decision, DENY)
        self.assertEqual(_decide("AGPL-3.0-only AND MIT OR Apache-2.0").decision, ALLOW)

    def test_with_exception_matches_specific_entry_first(self) -> None:
        self.assertEqual(_decide("GPL-2.0-only WITH Classpath-exception-2.0").decision, ALLOW)

    def test_with_exception_falls_back_to_base_license(self) -> None:
        verdict = _decide("GPL-2.0-only WITH Autoconf-exception-2.0")
        self.assertEqual(verdict.decision, REVIEW)
        self.assertEqual(
            verdict.reasons, ("GPL-2.0-only WITH Autoconf-exception-2.0 requires copyleft review",)
        )

    def test_unknown_license_fails_closed(self) -> None:
        verdict = _decide("LicenseRef-Proprietary")
        self.assertEqual(verdict.decision, DENY)
        self.assertEqual(verdict.reasons, ("LicenseRef-Proprietary is not on the allowlist",))

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(_decide("mit AND apache-2.0").decision, ALLOW)

    def test_policy_rejects_bare_string(self) -> None:
        with self.assertRaises(TypeError):
            LicensePolicy(allow="MIT")


class TestInventoryGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "click", "license": "BSD-3-Clause OR MIT"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, PASS)
        self.assertTrue(report.passed)
        self.assertEqual([c.decision for c in report.components], [ALLOW, ALLOW])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_copyleft_requires_review(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "readline", "license": "GPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, REVIEW)
        self.assertFalse(report.passed)
        self.assertEqual(report.components[1].decision, REVIEW)

    def test_denied_component_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "readline", "license": "GPL-3.0-only"},
                {"name": "server", "license": "AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, FAIL)
        self.assertEqual(
            [(c.name, c.decision) for c in report.components],
            [("requests", ALLOW), ("readline", REVIEW), ("server", DENY)],
        )
        self.assertEqual(report.components[2].reasons, ("AGPL-3.0-only is denylisted",))

    def test_malformed_expression_is_denied(self) -> None:
        report = evaluate_inventory([{"name": "odd", "license": "MIT XOR GPL-2.0-only"}], POLICY)
        self.assertEqual(report.status, FAIL)
        decision = report.components[0]
        self.assertEqual(decision.decision, DENY)
        self.assertIn("unknown operator 'XOR'", decision.reasons[0])

    def test_malformed_components_are_denied(self) -> None:
        components = ["MIT", {"license": "MIT"}, {"name": "x", "license": 3}]
        report = evaluate_inventory(components, POLICY)
        self.assertEqual(report.status, FAIL)
        self.assertEqual([c.decision for c in report.components], [DENY, DENY, DENY])
        self.assertEqual(report.components[0].name, "<component 0>")

    def test_inventory_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_inventory({"name": "x"}, POLICY)


if __name__ == "__main__":
    unittest.main()
