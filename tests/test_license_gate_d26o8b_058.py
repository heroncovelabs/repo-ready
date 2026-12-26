import unittest

from repo_ready.license_gate_d26o8b_058 import (
    ALLOW,
    DENY,
    REVIEW,
    Conjunction,
    Disjunction,
    License,
    LicenseExpressionError,
    LicensePolicy,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy.from_lists(
    allow=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only", "SSPL-1.0"],
    copyleft_review=["GPL-2.0-only", "LGPL-2.1-only", "MPL-2.0"],
)


class ParseExpressionTests(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-2.0-only"),
            Disjunction((License("MIT"), Conjunction((License("Apache-2.0"), License("GPL-2.0-only"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (MPL-2.0 AND ISC))"),
            Conjunction(
                (
                    Disjunction((License("MIT"), License("Apache-2.0"))),
                    Disjunction(
                        (License("BSD-3-Clause"), Conjunction((License("MPL-2.0"), License("ISC"))))
                    ),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Disjunction((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_lowercase_operators_and_or_later_suffix(self) -> None:
        self.assertEqual(
            parse_expression("gpl-2.0+ and LicenseRef-acme"),
            Conjunction((License("gpl-2.0+"), License("LicenseRef-acme"))),
        )

    def test_syntax_errors_raise_dedicated_error(self) -> None:
        malformed = [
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
            "MIT WITH Foo-exception+",
            "MIT && Apache-2.0",
            "MIT, Apache-2.0",
        ]
        for expression in malformed:
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operator_is_rejected(self) -> None:
        for expression in ("MIT XOR Apache-2.0", "(MIT NOT Apache-2.0)", "MIT Apache-2.0"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(expression)

    def test_non_string_is_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class EvaluateExpressionTests(unittest.TestCase):
    def test_or_picks_best_option(self) -> None:
        verdict = evaluate_expression("AGPL-3.0-only OR MIT", POLICY)
        self.assertEqual(verdict.decision, ALLOW)
        self.assertEqual(verdict.licenses, ("MIT",))

    def test_and_imposes_worst_option(self) -> None:
        verdict = evaluate_expression("MIT AND MPL-2.0 AND LGPL-2.1-only", POLICY)
        self.assertEqual(verdict.decision, REVIEW)
        self.assertEqual(verdict.licenses, ("MPL-2.0", "LGPL-2.1-only"))

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR Apache-2.0 AND SSPL-1.0", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("(MIT OR Apache-2.0) AND SSPL-1.0", POLICY).decision, DENY)

    def test_with_exception_matches_specific_policy_entry(self) -> None:
        verdict = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(verdict.decision, ALLOW)
        self.assertEqual(verdict.licenses, ("GPL-2.0-only WITH Classpath-exception-2.0",))

    def test_with_unlisted_exception_falls_back_to_license(self) -> None:
        verdict = evaluate_expression("GPL-2.0-only WITH GCC-exception-2.0", POLICY)
        self.assertEqual(verdict.decision, REVIEW)

    def test_unknown_license_is_denied(self) -> None:
        self.assertEqual(evaluate_expression("Foo-1.0", POLICY).decision, DENY)

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(evaluate_expression("mit or apache-2.0", POLICY).decision, ALLOW)

    def test_accepts_parsed_tree(self) -> None:
        tree = parse_expression("MIT AND AGPL-3.0-only")
        self.assertEqual(evaluate_expression(tree, POLICY).decision, DENY)


class EvaluateInventoryTests(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.31.0", "license": "Apache-2.0"},
                {"name": "dual", "version": "1.0", "license": "MIT OR AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])
        self.assertEqual(report.decisions[1].reason, "allowed by policy: MIT")

    def test_policy_review(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "2", "license": "LGPL-2.1-only"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[1].reason, "requires copyleft review: LGPL-2.1-only")

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1", "license": "MIT"},
                {"name": "mongo", "version": "6", "license": "SSPL-1.0"},
                {"name": "broken", "version": "0.1", "license": "MIT XOR GPL-2.0-only"},
                {"name": "nolicense", "version": "0.2"},
                {"name": "mystery", "version": "0.3", "license": "Foo-1.0"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["ok"].decision, ALLOW)
        self.assertEqual(decisions["mongo"].decision, DENY)
        self.assertIn("SSPL-1.0", decisions["mongo"].reason)
        self.assertEqual(decisions["broken"].decision, DENY)
        self.assertTrue(decisions["broken"].reason.startswith("malformed expression: unknown operator"))
        self.assertEqual(decisions["nolicense"].decision, DENY)
        self.assertEqual(decisions["nolicense"].reason, "missing license expression")
        self.assertEqual(decisions["mystery"].decision, DENY)

    def test_empty_inventory_passes(self) -> None:
        self.assertEqual(evaluate_inventory([], POLICY).status, "pass")


if __name__ == "__main__":
    unittest.main()
