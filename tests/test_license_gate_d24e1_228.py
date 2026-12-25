import unittest

from repo_ready.license_gate_d24e1_228 import (
    ALLOW,
    DENY,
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

POLICY = LicensePolicy.from_lists(
    allowlist=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denylist=["GPL-3.0-only", "AGPL-3.0-only"],
    copyleft_review=["LGPL-2.1-only", "MPL-2.0"],
)


def decide(text: str) -> str:
    return evaluate_expression(parse_expression(text), POLICY)[0]


class TestParsing(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only"),
            OrExpression((License("MIT"), AndExpression((License("Apache-2.0"), License("GPL-3.0-only"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        expression = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (MPL-2.0)))")
        self.assertEqual(
            expression,
            AndExpression(
                (
                    OrExpression((License("MIT"), License("Apache-2.0"))),
                    OrExpression((License("BSD-3-Clause"), License("MPL-2.0"))),
                )
            ),
        )
        self.assertEqual(str(expression), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR MPL-2.0)")

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            OrExpression((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_or_later_and_license_ref(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-acme"),
            AndExpression((License("GPL-2.0+"), License("LicenseRef-acme"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT)",
            "()",
            "MIT Apache-2.0",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "MIT AND AND Apache-2.0",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ("MIT XOR Apache-2.0", "(MIT NOT Apache-2.0)", "MIT && Apache-2.0", "MIT | Apache-2.0"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_lowercase_operators_raise(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'and'"):
            parse_expression("MIT and Apache-2.0")
        with self.assertRaisesRegex(LicenseExpressionError, "must be uppercase"):
            parse_expression("MIT AND or")

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluation(unittest.TestCase):
    def test_or_picks_most_permissive(self) -> None:
        self.assertEqual(decide("GPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(decide("GPL-3.0-only OR MPL-2.0"), REVIEW)

    def test_and_imposes_most_restrictive(self) -> None:
        self.assertEqual(decide("MIT AND MPL-2.0"), REVIEW)
        self.assertEqual(decide("MIT AND GPL-3.0-only"), DENY)

    def test_nested_precedence(self) -> None:
        self.assertEqual(decide("MIT OR Apache-2.0 AND GPL-3.0-only"), ALLOW)
        self.assertEqual(decide("(MIT OR Apache-2.0) AND GPL-3.0-only"), DENY)
        self.assertEqual(decide("(GPL-3.0-only OR (MIT AND LGPL-2.1-only)) AND Apache-2.0"), REVIEW)

    def test_with_exception_matches_full_term_first(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(decide("GPL-2.0-only"), DENY)

    def test_with_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(decide("GPL-3.0-only WITH GCC-exception-3.1"), DENY)
        self.assertEqual(decide("MIT WITH LLVM-exception"), ALLOW)

    def test_unlisted_license_fails_closed(self) -> None:
        decision, reasons = evaluate_expression(parse_expression("WTFPL"), POLICY)
        self.assertEqual(decision, DENY)
        self.assertEqual(reasons, ("WTFPL: not in allowlist",))

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(decide("mit"), ALLOW)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy.from_lists(allowlist=["MIT"], denylist=["MIT"])
        self.assertEqual(evaluate_expression(parse_expression("MIT"), policy)[0], DENY)


class TestInventoryGate(unittest.TestCase):
    def test_policy_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.31.0", "license": "Apache-2.0"},
                {"name": "click", "license": "BSD-3-Clause OR GPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW])
        self.assertEqual(report.decisions[1].reasons, ("BSD-3-Clause: allowlisted",))

    def test_policy_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "weak", "license": "MIT AND LGPL-2.1-only"},
                {"name": "strong", "license": "AGPL-3.0-only"},
                {"name": "broken", "license": "MIT OR"},
                {"name": "missing"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        by_name = {item.name: item for item in report.decisions}
        self.assertEqual(by_name["ok"].decision, ALLOW)
        self.assertEqual(by_name["ok"].version, "1.0")
        self.assertEqual(by_name["weak"].decision, REVIEW)
        self.assertEqual(by_name["weak"].reasons, ("LGPL-2.1-only: copyleft review required",))
        self.assertEqual(by_name["strong"].decision, DENY)
        self.assertEqual(by_name["strong"].reasons, ("AGPL-3.0-only: denylisted",))
        self.assertEqual(by_name["broken"].decision, DENY)
        self.assertIn("malformed license expression", by_name["broken"].reasons[0])
        self.assertEqual(by_name["missing"].decision, DENY)
        self.assertEqual(by_name["missing"].reasons, ("missing license",))

    def test_review_only_inventory_does_not_pass(self) -> None:
        report = evaluate_inventory([{"name": "mpl", "license": "MPL-2.0"}], POLICY)
        self.assertEqual(report.status, REVIEW)
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
