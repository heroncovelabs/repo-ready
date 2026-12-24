import unittest

from repo_ready.license_gate_m23_d04 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate,
    evaluate_inventory,
    parse_expression,
)

MIT = License("MIT")
APACHE = License("Apache-2.0")
GPL = License("GPL-3.0-only")


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT "), MIT)

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only"),
            Or((MIT, And((APACHE, GPL)))),
        )
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 OR GPL-3.0-only"),
            Or((And((MIT, APACHE)), GPL)),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (GPL-3.0-only OR (BSD-2-Clause AND ISC))"),
            And(
                (
                    Or((MIT, APACHE)),
                    Or((GPL, And((License("BSD-2-Clause"), License("ISC"))))),
                )
            ),
        )

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-or-later", "Classpath-exception-2.0"), MIT)),
        )

    def test_lowercase_operators_and_plus_suffix(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ with Bison-exception-2.2 or LicenseRef-acme"),
            Or((License("GPL-2.0+", "Bison-exception-2.2"), License("LicenseRef-acme"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        cases = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT OR OR Apache-2.0",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "GPL-2.0-only WITH Classpath-exception-2.0+",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operator_rejected(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT And Apache-2.0", "MIT Apache-2.0"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(text)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluate(unittest.TestCase):
    def test_precedence_affects_result(self) -> None:
        def accepts(term: License) -> bool:
            return term.id == "MIT"

        self.assertTrue(evaluate(parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only"), accepts))
        self.assertFalse(evaluate(parse_expression("(MIT OR Apache-2.0) AND GPL-3.0-only"), accepts))

    def test_with_exception_passed_to_predicate(self) -> None:
        def accepts(term: License) -> bool:
            return term.exception == "Classpath-exception-2.0"

        self.assertTrue(evaluate(parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"), accepts))
        self.assertFalse(evaluate(parse_expression("GPL-2.0-only"), accepts))


POLICY = LicensePolicy.build(
    allow=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only", "SSPL-1.0"],
    copyleft_review=["LGPL-2.1-only", "GPL-2.0-only"],
)


def decide(expression: object) -> tuple[str, str]:
    report = evaluate_inventory([{"name": "pkg", "version": "1.0", "license": expression}], POLICY)
    decision = report.decisions[0]
    return decision.decision, decision.reason


class TestPolicy(unittest.TestCase):
    def test_allowlisted_license_passes(self) -> None:
        self.assertEqual(decide("MIT"), (ALLOW, "MIT is allowed"))
        self.assertEqual(decide("mit")[0], ALLOW)

    def test_denylisted_license_denied(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only"), (DENY, "AGPL-3.0-only is on the denylist"))

    def test_unlisted_license_fails_closed(self) -> None:
        self.assertEqual(decide("WTFPL"), (DENY, "WTFPL is not on any policy list"))

    def test_copyleft_review(self) -> None:
        self.assertEqual(decide("LGPL-2.1-only"), (REVIEW, "LGPL-2.1-only requires copyleft review"))

    def test_or_picks_most_permissive_option(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), (ALLOW, "MIT is allowed"))
        self.assertEqual(decide("AGPL-3.0-only OR LGPL-2.1-only")[0], REVIEW)

    def test_and_imposes_most_restrictive_term(self) -> None:
        self.assertEqual(decide("MIT AND SSPL-1.0"), (DENY, "SSPL-1.0 is on the denylist"))
        self.assertEqual(decide("MIT AND LGPL-2.1-only")[0], REVIEW)

    def test_nested_precedence_in_policy(self) -> None:
        self.assertEqual(decide("MIT OR Apache-2.0 AND AGPL-3.0-only")[0], ALLOW)
        self.assertEqual(decide("(MIT OR Apache-2.0) AND AGPL-3.0-only")[0], DENY)

    def test_with_exception_matches_specific_term_first(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0")[0], ALLOW)
        self.assertEqual(decide("GPL-2.0-only")[0], REVIEW)
        self.assertEqual(decide("GPL-2.0-only WITH GCC-exception-2.0")[0], REVIEW)

    def test_denylisted_license_denied_despite_exception(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only WITH Classpath-exception-2.0")[0], DENY)

    def test_malformed_or_missing_expression_denied(self) -> None:
        decision, reason = decide("MIT XOR Apache-2.0")
        self.assertEqual(decision, DENY)
        self.assertIn("malformed license expression", reason)
        self.assertEqual(decide(None), (DENY, "no license declared"))
        self.assertEqual(decide(" "), (DENY, "no license declared"))
        self.assertEqual(decide(42)[0], DENY)


class TestGateReport(unittest.TestCase):
    def test_gate_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "Apache-2.0 OR GPL-3.0-only"}],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([d.name for d in report.decisions], ["a", "b"])
        self.assertIsNone(report.decisions[0].version)

    def test_gate_needs_review(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "LGPL-2.1-only"}], POLICY
        )
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)

    def test_gate_fails_on_any_denied_component(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "2.1", "license": "LGPL-2.1-only"},
                {"name": "b", "version": "0.3", "license": "SSPL-1.0"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [REVIEW, DENY])
        self.assertEqual(report.decisions[1].version, "0.3")


if __name__ == "__main__":
    unittest.main()
