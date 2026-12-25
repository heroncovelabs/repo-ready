import unittest

from repo_ready.license_gate_d25o5_085 import (
    ALLOW,
    DENY,
    REVIEW,
    Conjunction,
    Disjunction,
    License,
    LicenseExpressionError,
    LicensePolicy,
    alternatives,
    evaluate,
    evaluate_component,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only", "MPL-2.0"}),
)


def accepts(*names: str):
    return lambda term: str(term) in names


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Disjunction(
                (License("MIT"), Conjunction((License("Apache-2.0"), License("BSD-3-Clause"))))
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            Conjunction(
                (
                    Disjunction((License("MIT"), License("Apache-2.0"))),
                    Disjunction(
                        (License("BSD-3-Clause"), Conjunction((License("ISC"), License("Zlib"))))
                    ),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 OR MIT"),
            Disjunction(
                (License("GPL-2.0-or-later", "Classpath-exception-2.0"), License("MIT"))
            ),
        )

    def test_plus_and_license_ref_identifiers(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-Custom"),
            Conjunction((License("GPL-2.0+"), License("LicenseRef-Custom"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, text: object, message: str) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, message):
            parse_expression(text)  # type: ignore[arg-type]

    def test_empty(self) -> None:
        self.assert_rejected("   ", "empty")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0", "end of expression")
        self.assert_rejected("MIT)", r"unbalanced '\)'")
        self.assert_rejected("()", "expected license id")
        self.assert_rejected("MIT (Apache-2.0)", r"expected operator before '\('")

    def test_dangling_operators(self) -> None:
        self.assert_rejected("MIT AND", "end of expression")
        self.assert_rejected("OR MIT", "expected license id")
        self.assert_rejected("MIT WITH", "end of expression")
        self.assert_rejected("MIT WITH (Classpath-exception-2.0)", "expected exception id")

    def test_unknown_operators(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assert_rejected("MIT and Apache-2.0", "unknown operator 'and'")
        self.assert_rejected("MIT AND or", "upper case")

    def test_with_requires_simple_license(self) -> None:
        self.assert_rejected("(MIT OR GPL-2.0-only) WITH Classpath-exception-2.0", "unexpected operator 'WITH'")

    def test_invalid_characters(self) -> None:
        self.assert_rejected("MIT & Apache-2.0", "invalid character '&'")
        self.assert_rejected("MIT, Apache-2.0", "invalid character ','")

    def test_non_string(self) -> None:
        self.assert_rejected(None, "must be a string")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluate(unittest.TestCase):
    def test_precedence_changes_outcome(self) -> None:
        accepted = accepts("MIT")
        self.assertTrue(evaluate(parse_expression("MIT OR GPL-3.0-only AND AGPL-3.0-only"), accepted))
        self.assertFalse(evaluate(parse_expression("(MIT OR GPL-3.0-only) AND AGPL-3.0-only"), accepted))

    def test_with_exception_is_distinct_term(self) -> None:
        expression = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertTrue(evaluate(expression, accepts("GPL-2.0-only WITH Classpath-exception-2.0")))
        self.assertFalse(evaluate(expression, accepts("GPL-2.0-only")))

    def test_alternatives_expand_to_choices(self) -> None:
        expression = parse_expression("(MIT OR Apache-2.0) AND (ISC OR MIT)")
        self.assertEqual(
            alternatives(expression),
            [
                (License("MIT"), License("ISC")),
                (License("MIT"),),
                (License("Apache-2.0"), License("ISC")),
                (License("Apache-2.0"), License("MIT")),
            ],
        )


class TestPolicy(unittest.TestCase):
    def decide(self, expression: object) -> str:
        return evaluate_component({"name": "pkg", "license": expression}, POLICY).decision

    def test_allowlisted(self) -> None:
        self.assertEqual(self.decide("MIT AND Apache-2.0"), ALLOW)

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(self.decide("mit"), ALLOW)

    def test_denylisted(self) -> None:
        self.assertEqual(self.decide("MIT AND AGPL-3.0-only"), DENY)

    def test_unlisted_license_fails_closed(self) -> None:
        self.assertEqual(self.decide("WTFPL"), DENY)

    def test_copyleft_needs_review(self) -> None:
        self.assertEqual(self.decide("MIT AND MPL-2.0"), REVIEW)

    def test_or_picks_best_alternative(self) -> None:
        self.assertEqual(self.decide("AGPL-3.0-only OR MPL-2.0"), REVIEW)
        self.assertEqual(self.decide("AGPL-3.0-only OR (MPL-2.0 OR MIT)"), ALLOW)

    def test_nested_precedence_decides_policy(self) -> None:
        self.assertEqual(self.decide("MIT OR SSPL-1.0 AND Apache-2.0"), ALLOW)
        self.assertEqual(self.decide("(MIT OR SSPL-1.0) AND AGPL-3.0-only"), DENY)

    def test_with_exception_overrides_copyleft_review(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(self.decide("GPL-2.0-only WITH GCC-exception-3.1"), REVIEW)
        self.assertEqual(self.decide("AGPL-3.0-only WITH Classpath-exception-2.0"), DENY)

    def test_malformed_or_missing_license_is_denied(self) -> None:
        decision = evaluate_component({"name": "bad", "license": "MIT XOR GPL-2.0-only"}, POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertIn("unknown operator 'XOR'", decision.reasons[0])
        self.assertEqual(self.decide(None), DENY)

    def test_component_decision_details(self) -> None:
        decision = evaluate_component(
            {"name": "lib", "version": "1.2.0", "license": "SSPL-1.0 OR (MIT AND MPL-2.0)"}, POLICY
        )
        self.assertEqual(decision.name, "lib")
        self.assertEqual(decision.version, "1.2.0")
        self.assertEqual(decision.expression, "SSPL-1.0 OR (MIT AND MPL-2.0)")
        self.assertEqual(decision.decision, REVIEW)
        self.assertEqual(decision.licenses, ("MIT", "MPL-2.0"))
        self.assertEqual(
            decision.reasons, ("MIT is allowlisted", "MPL-2.0 is copyleft and needs review")
        )


class TestInventory(unittest.TestCase):
    def test_inventory_passes(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "Apache-2.0 OR GPL-2.0-only"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([item.decision for item in report.components], [ALLOW, ALLOW])

    def test_inventory_review(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "LGPL-2.1-only"}], POLICY
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, REVIEW)

    def test_inventory_fails(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "license": "MPL-2.0"},
                {"name": "b", "license": "AGPL-3.0-only"},
                {"name": "c", "license": "MIT ("},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        self.assertEqual([item.decision for item in report.components], [REVIEW, DENY, DENY])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
