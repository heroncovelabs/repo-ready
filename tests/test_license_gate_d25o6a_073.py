import unittest

from repo_ready.license_gate_d25o6a_073 import (
    AndExpression,
    Component,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate,
    evaluate_component,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-3.0-only", "LGPL-2.1-only"}),
)


def allowed(*ids: str):
    names = set(ids)
    return lambda term: str(term) in names


class TestParsing(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpression(
                (LicenseTerm("MIT"), AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))))
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            AndExpression(
                (
                    OrExpression((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    OrExpression(
                        (LicenseTerm("BSD-3-Clause"), AndExpression((LicenseTerm("ISC"), LicenseTerm("Zlib"))))
                    ),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 OR MIT"),
            OrExpression((LicenseTerm("GPL-2.0-or-later", "Classpath-exception-2.0"), LicenseTerm("MIT"))),
        )

    def test_lower_case_operators_and_plus_suffix(self) -> None:
        self.assertEqual(
            parse_expression("LGPL-2.1+ and LicenseRef-custom"),
            AndExpression((LicenseTerm("LGPL-2.1+"), LicenseTerm("LicenseRef-custom"))),
        )

    def test_round_trip_rendering(self) -> None:
        text = "(MIT OR Apache-2.0) AND GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertEqual(str(parse_expression(text)), text)


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for text in [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH a-exception WITH b-exception",
            "(MIT) WITH Classpath-exception-2.0",
            "MIT AND AND Apache-2.0",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
            "-MIT",
        ]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operator_is_rejected(self) -> None:
        for text in ["MIT XOR Apache-2.0", "MIT And Apache-2.0", "MIT Apache-2.0"]:
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, "operator"):
                    parse_expression(text)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluate(unittest.TestCase):
    def test_precedence_affects_result(self) -> None:
        is_ok = allowed("MIT")
        self.assertTrue(evaluate("MIT OR Apache-2.0 AND BSD-3-Clause", is_ok))
        self.assertFalse(evaluate("(MIT OR Apache-2.0) AND BSD-3-Clause", is_ok))

    def test_with_exception_is_part_of_term(self) -> None:
        is_ok = allowed("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertTrue(evaluate("GPL-2.0-only WITH Classpath-exception-2.0", is_ok))
        self.assertFalse(evaluate("GPL-2.0-only", is_ok))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate("MIT XOR Apache-2.0", allowed("MIT"))


class TestPolicy(unittest.TestCase):
    def decide(self, expression: str | None):
        return evaluate_component(Component("pkg", expression), POLICY)

    def test_allowlisted_license_passes(self) -> None:
        decision = self.decide("mit")
        self.assertEqual(decision.verdict, "allow")
        self.assertEqual(decision.reasons, ("mit: allowlisted",))

    def test_denylisted_license_fails(self) -> None:
        decision = self.decide("AGPL-3.0-only")
        self.assertEqual(decision.verdict, "deny")
        self.assertEqual(decision.reasons, ("AGPL-3.0-only: denylisted",))

    def test_unlisted_license_fails_closed(self) -> None:
        decision = self.decide("WTFPL")
        self.assertEqual(decision.verdict, "deny")
        self.assertEqual(decision.reasons, ("WTFPL: not on allowlist",))

    def test_copyleft_requires_review(self) -> None:
        self.assertEqual(self.decide("GPL-3.0-only").verdict, "review")

    def test_or_picks_most_lenient_option(self) -> None:
        decision = self.decide("AGPL-3.0-only OR MIT")
        self.assertEqual(decision.verdict, "allow")
        self.assertEqual(decision.reasons, ("MIT: allowlisted",))

    def test_and_takes_strictest_verdict(self) -> None:
        decision = self.decide("MIT AND (GPL-3.0-only OR SSPL-1.0)")
        self.assertEqual(decision.verdict, "review")
        self.assertEqual(decision.reasons, ("MIT: allowlisted", "GPL-3.0-only: requires copyleft review"))

    def test_with_exception_matches_full_term_then_base_license(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0").verdict, "allow")
        self.assertEqual(self.decide("GPL-3.0-only WITH GCC-exception-3.1").verdict, "review")
        self.assertEqual(self.decide("GPL-2.0-only WITH LLVM-exception").verdict, "deny")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"MIT"}))
        self.assertEqual(evaluate_component(Component("pkg", "MIT"), policy).verdict, "deny")

    def test_missing_or_malformed_license_is_denied(self) -> None:
        self.assertEqual(self.decide(None).reasons, ("no license declared",))
        decision = self.decide("MIT XOR Apache-2.0")
        self.assertEqual(decision.verdict, "deny")
        self.assertIn("invalid license expression", decision.reasons[0])


class TestInventory(unittest.TestCase):
    def test_all_allowed_inventory_passes(self) -> None:
        report = evaluate_inventory(
            [Component("requests", "Apache-2.0", "2.32.0"), {"name": "click", "license": "BSD-3-Clause"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([d.component.name for d in report.decisions], ["requests", "click"])
        self.assertEqual(report.decisions[0].component.version, "2.32.0")

    def test_review_blocks_gate(self) -> None:
        report = evaluate_inventory([Component("a", "MIT"), Component("b", "LGPL-2.1-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")

    def test_denied_component_fails_gate(self) -> None:
        report = evaluate_inventory(
            [Component("a", "MIT"), Component("b", "GPL-3.0-only"), Component("c", "MIT OR (")],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertEqual([d.component.name for d in report.by_verdict("deny")], ["c"])
        self.assertEqual([d.component.name for d in report.by_verdict("review")], ["b"])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
