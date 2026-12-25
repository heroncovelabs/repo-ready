import unittest

from repo_ready.license_gate_d24e1_391 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpr,
    Component,
    LicenseExpressionError,
    LicensePolicy,
    LicenseRef,
    OrExpr,
    evaluate,
    evaluate_component,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause"}),
    deny=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only"}),
)


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseRef("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpr(
                (
                    LicenseRef("MIT"),
                    AndExpr((LicenseRef("Apache-2.0"), LicenseRef("BSD-3-Clause"))),
                )
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0) AND (ISC OR (Zlib)))")
        self.assertEqual(
            node,
            AndExpr(
                (
                    OrExpr((LicenseRef("MIT"), LicenseRef("Apache-2.0"))),
                    OrExpr((LicenseRef("ISC"), LicenseRef("Zlib"))),
                )
            ),
        )
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND (ISC OR Zlib)")

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            OrExpr(
                (
                    LicenseRef("GPL-2.0-only", "Classpath-exception-2.0"),
                    LicenseRef("MIT"),
                )
            ),
        )

    def test_license_ref_and_plus_identifiers(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-acme AND GPL-2.0+"),
            AndExpr((LicenseRef("LicenseRef-acme"), LicenseRef("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, text: str) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(text)

    def test_malformed_expressions(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT OR OR Apache-2.0",
            "(MIT",
            "MIT)",
            "()",
            "MIT Apache-2.0",
            "MIT WITH",
            "(MIT) WITH Classpath-exception-2.0",
            "MIT WITH AND",
        ):
            with self.subTest(text=text):
                self.assertRejected(text)

    def test_unknown_operators(self) -> None:
        for text in ("MIT & Apache-2.0", "MIT | ISC", "MIT/ISC", "MIT, ISC", "MIT and ISC"):
            with self.subTest(text=text):
                self.assertRejected(text)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluate(unittest.TestCase):
    def test_precedence_in_evaluation(self) -> None:
        # MIT OR (Apache-2.0 AND GPL-3.0-only): MIT alone satisfies it.
        self.assertTrue(evaluate("MIT OR Apache-2.0 AND GPL-3.0-only", {"MIT"}))
        # (MIT OR Apache-2.0) AND GPL-3.0-only: GPL is required.
        self.assertFalse(evaluate("(MIT OR Apache-2.0) AND GPL-3.0-only", {"MIT"}))

    def test_with_exception_matching(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(evaluate(expression, {"gpl-2.0-only with classpath-exception-2.0"}))
        self.assertTrue(evaluate(expression, {"GPL-2.0-only"}))
        self.assertFalse(evaluate(expression, {"Classpath-exception-2.0"}))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate("MIT AND (", {"MIT"})


class TestPolicyGate(unittest.TestCase):
    def decide(self, license_text: str | None) -> str:
        return evaluate_component(Component("pkg", license_text), POLICY).decision

    def test_term_decisions(self) -> None:
        self.assertEqual(self.decide("MIT"), ALLOW)
        self.assertEqual(self.decide("GPL-2.0-only"), REVIEW)
        self.assertEqual(self.decide("AGPL-3.0-only"), DENY)
        self.assertEqual(self.decide("WTFPL"), DENY)

    def test_or_picks_best_and_and_picks_worst(self) -> None:
        self.assertEqual(self.decide("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(self.decide("MIT AND GPL-2.0-only"), REVIEW)
        self.assertEqual(self.decide("MIT AND (GPL-2.0-only OR SSPL-1.0)"), REVIEW)
        self.assertEqual(self.decide("(MIT OR GPL-2.0-only) AND SSPL-1.0"), DENY)

    def test_with_exception_listed_verbatim_wins(self) -> None:
        policy = LicensePolicy(
            allow=frozenset({"GPL-2.0-only WITH Classpath-exception-2.0"}),
            copyleft_review=frozenset({"GPL-2.0-only"}),
        )

        def decide(text: str) -> str:
            return evaluate_component(Component("jdk", text), policy).decision

        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(decide("GPL-2.0-only WITH GCC-exception-3.1"), REVIEW)
        self.assertEqual(decide("GPL-2.0-only"), REVIEW)

    def test_missing_and_malformed_licenses_fail_closed(self) -> None:
        self.assertEqual(self.decide(None), DENY)
        self.assertEqual(self.decide(""), DENY)
        decision = evaluate_component(Component("bad", "MIT && ISC"), POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertIn("invalid expression", decision.reasons[0])

    def test_inventory_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "Apache-2.0"),
                Component("click", "BSD-3-Clause"),
                Component("dual", "MIT OR GPL-2.0-only"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW] * 3)
        self.assertEqual(report.decisions[2].reasons, ("MIT is allowlisted",))

    def test_inventory_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "MIT"),
                Component("copyleft", "LGPL-2.1-only"),
                Component("banned", "SSPL-1.0"),
                Component("broken", "MIT OR"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(
            [(d.name, d.decision) for d in report.decisions],
            [("ok", ALLOW), ("copyleft", REVIEW), ("banned", DENY), ("broken", DENY)],
        )
        self.assertEqual(
            [d.name for d in report.by_decision(DENY)], ["banned", "broken"]
        )
        self.assertEqual(
            report.decisions[1].reasons, ("LGPL-2.1-only requires copyleft review",)
        )


if __name__ == "__main__":
    unittest.main()
