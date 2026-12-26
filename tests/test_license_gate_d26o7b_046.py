import unittest

from repo_ready.license_gate_d26o7b_046 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    Component,
    LicenseExpressionError,
    LicenseId,
    LicensePolicy,
    Or,
    WithException,
    evaluate_component,
    evaluate_inventory,
    parse_expression,
    satisfies,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"LGPL-2.1-only", "MPL-2.0", "GPL-2.0-only"}),
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((LicenseId("MIT"), And((LicenseId("Apache-2.0"), LicenseId("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            And((Or((LicenseId("MIT"), LicenseId("Apache-2.0"))), LicenseId("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("((MIT AND (ISC OR Zlib)))"),
            And((LicenseId("MIT"), Or((LicenseId("ISC"), LicenseId("Zlib"))))),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((WithException(LicenseId("GPL-2.0-only"), "Classpath-exception-2.0"), LicenseId("MIT"))),
        )

    def test_license_ref_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-Custom AND GPL-2.0+"),
            And((LicenseId("LicenseRef-Custom"), LicenseId("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        bad = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT WITH",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "MIT WITH AND",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ["MIT XOR Apache-2.0", "MIT & Apache-2.0", "MIT and Apache-2.0", "MIT, ISC"]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestSatisfies(unittest.TestCase):
    def test_precedence_affects_result(self) -> None:
        allowed = {"MIT"}
        self.assertTrue(satisfies("MIT OR GPL-3.0-only AND Apache-2.0", allowed))
        self.assertFalse(satisfies("(MIT OR GPL-3.0-only) AND Apache-2.0", allowed))

    def test_case_insensitive(self) -> None:
        self.assertTrue(satisfies("mit AND apache-2.0", {"MIT", "Apache-2.0"}))

    def test_with_exception_full_form_or_base(self) -> None:
        expr = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(satisfies(expr, {"GPL-2.0-only WITH Classpath-exception-2.0"}))
        self.assertTrue(satisfies(expr, {"GPL-2.0-only"}))
        self.assertFalse(satisfies(expr, {"Classpath-exception-2.0"}))

    def test_malformed_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            satisfies("MIT OR", {"MIT"})


class TestPolicyGate(unittest.TestCase):
    def decide(self, expression: str) -> str:
        return evaluate_component(Component("pkg", expression), POLICY).decision

    def test_term_decisions(self) -> None:
        self.assertEqual(self.decide("MIT"), ALLOW)
        self.assertEqual(self.decide("MPL-2.0"), REVIEW)
        self.assertEqual(self.decide("AGPL-3.0-only"), DENY)
        self.assertEqual(self.decide("WTFPL"), DENY)

    def test_or_picks_best_and_and_picks_worst(self) -> None:
        self.assertEqual(self.decide("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(self.decide("MIT AND MPL-2.0"), REVIEW)
        self.assertEqual(self.decide("MIT AND (SSPL-1.0 OR LGPL-2.1-only)"), REVIEW)
        self.assertEqual(self.decide("MIT OR MPL-2.0 AND SSPL-1.0"), ALLOW)
        self.assertEqual(self.decide("(MIT OR MPL-2.0) AND SSPL-1.0"), DENY)

    def test_with_exception_policy(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(self.decide("GPL-2.0-only WITH GCC-exception-3.1"), REVIEW)
        self.assertEqual(self.decide("AGPL-3.0-only WITH Some-exception"), DENY)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"mit"}))
        self.assertEqual(evaluate_component(Component("x", "MIT"), policy).decision, DENY)

    def test_reasons_name_driving_terms(self) -> None:
        decision = evaluate_component(Component("lib", "MIT AND MPL-2.0", "1.2.0"), POLICY)
        self.assertEqual(decision.name, "lib")
        self.assertEqual(decision.version, "1.2.0")
        self.assertEqual(decision.reasons, ("copyleft review required for MPL-2.0",))

    def test_malformed_component_is_denied(self) -> None:
        decision = evaluate_component(Component("bad", "MIT XOR ISC"), POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertIn("malformed license expression", decision.reasons[0])

    def test_inventory_passes(self) -> None:
        report = evaluate_inventory(
            [Component("a", "MIT"), {"name": "b", "version": "2.0", "license": "Apache-2.0 OR GPL-3.0-only"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])

    def test_inventory_review(self) -> None:
        report = evaluate_inventory([Component("a", "MIT"), Component("b", "LGPL-2.1-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")

    def test_inventory_fails(self) -> None:
        report = evaluate_inventory(
            [
                Component("a", "MIT"),
                Component("b", "MPL-2.0"),
                Component("c", "SSPL-1.0"),
                {"name": "d", "license": None},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, REVIEW, DENY, DENY])


if __name__ == "__main__":
    unittest.main()
