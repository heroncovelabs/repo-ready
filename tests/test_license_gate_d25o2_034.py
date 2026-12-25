import unittest

from repo_ready.license_gate_d25o2_034 import (
    And,
    Component,
    License,
    LicensePolicy,
    Or,
    SpdxExpressionError,
    Verdict,
    evaluate,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only"}),
)


def accepts(*keys: str):
    return lambda term: term.key in keys


class ParseTests(unittest.TestCase):
    def test_single_license(self) -> None:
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
        node = parse_expression("((MIT AND (Apache-2.0 OR BSD-3-Clause)) OR GPL-2.0-only)")
        self.assertEqual(
            node,
            Or(
                (
                    And((License("MIT"), Or((License("Apache-2.0"), License("BSD-3-Clause"))))),
                    License("GPL-2.0-only"),
                )
            ),
        )

    def test_with_exception_binds_tightest(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(node, Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))))
        self.assertEqual(node.operands[0].key, "GPL-2.0-only WITH Classpath-exception-2.0")

    def test_license_ref_and_or_later_suffix(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-acme AND GPL-2.0+"),
            And((License("LicenseRef-acme"), License("GPL-2.0+"))),
        )


class EvaluateTests(unittest.TestCase):
    def test_precedence_affects_result(self) -> None:
        is_ok = accepts("MIT")
        self.assertTrue(evaluate(parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"), is_ok))
        self.assertFalse(evaluate(parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"), is_ok))

    def test_exception_is_part_of_term(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertTrue(evaluate(node, accepts("GPL-2.0-only WITH Classpath-exception-2.0")))
        self.assertFalse(evaluate(node, accepts("GPL-2.0-only")))


class SyntaxErrorTests(unittest.TestCase):
    def assert_rejected(self, expression: str) -> SpdxExpressionError:
        with self.assertRaises(SpdxExpressionError) as ctx:
            parse_expression(expression)
        return ctx.exception

    def test_malformed_expressions(self) -> None:
        for expression in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT)",
            "()",
            "MIT AND AND Apache-2.0",
            "MIT WITH",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT WITH OR",
            "MIT, Apache-2.0",
        ):
            with self.subTest(expression=expression):
                self.assert_rejected(expression)

    def test_unknown_operator(self) -> None:
        error = self.assert_rejected("MIT XOR Apache-2.0")
        self.assertIn("unknown operator 'XOR'", str(error))
        self.assertEqual(error.position, 4)

    def test_operators_are_case_sensitive(self) -> None:
        self.assertIn("unknown operator 'and'", str(self.assert_rejected("MIT and Apache-2.0")))

    def test_error_is_value_error(self) -> None:
        self.assertIsInstance(self.assert_rejected("MIT &"), ValueError)


class PolicyGateTests(unittest.TestCase):
    def decide(self, expression: str):
        report = evaluate_inventory([Component("pkg", expression)], POLICY)
        return report.decisions[0]

    def test_inventory_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "Apache-2.0"),
                Component("click", "BSD-3-Clause"),
                Component("dual", "GPL-3.0-or-later OR MIT"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.verdict for d in report.decisions], [Verdict.ALLOW] * 3)
        self.assertEqual(report.decisions[2].reasons, ("MIT: allowlisted",))

    def test_inventory_fails_and_reports_per_component(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "MIT"),
                Component("copyleft", "LGPL-2.1-only"),
                Component("banned", "MIT AND AGPL-3.0-only"),
                Component("broken", "MIT OR"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(
            [(d.name, d.verdict) for d in report.decisions],
            [
                ("ok", Verdict.ALLOW),
                ("copyleft", Verdict.REVIEW),
                ("banned", Verdict.DENY),
                ("broken", Verdict.DENY),
            ],
        )
        self.assertEqual(report.decisions[1].reasons, ("LGPL-2.1-only: copyleft requires review",))
        self.assertEqual(report.decisions[2].reasons, ("AGPL-3.0-only: denylisted",))
        self.assertTrue(report.decisions[3].reasons[0].startswith("invalid expression:"))
        self.assertEqual([d.name for d in report.by_verdict(Verdict.DENY)], ["banned", "broken"])

    def test_review_alone_fails_gate(self) -> None:
        report = evaluate_inventory([Component("gpl", "GPL-2.0-only")], POLICY)
        self.assertFalse(report.passed)

    def test_unlisted_license_is_denied(self) -> None:
        decision = self.decide("WTFPL")
        self.assertEqual(decision.verdict, Verdict.DENY)
        self.assertEqual(decision.reasons, ("WTFPL: not allowlisted",))

    def test_with_exception_allowlisted_over_base_review(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0").verdict, Verdict.ALLOW)
        self.assertEqual(self.decide("GPL-2.0-only").verdict, Verdict.REVIEW)

    def test_with_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(self.decide("AGPL-3.0-only WITH Classpath-exception-2.0").verdict, Verdict.DENY)
        self.assertEqual(self.decide("MIT WITH Some-exception").verdict, Verdict.ALLOW)

    def test_nested_and_or_precedence_in_policy(self) -> None:
        self.assertEqual(self.decide("MIT OR AGPL-3.0-only AND Apache-2.0").verdict, Verdict.ALLOW)
        self.assertEqual(self.decide("(MIT OR AGPL-3.0-only) AND GPL-2.0-only").verdict, Verdict.REVIEW)
        self.assertEqual(
            self.decide("((AGPL-3.0-only OR WTFPL) AND MIT) OR (GPL-3.0-or-later AND Apache-2.0)").verdict,
            Verdict.REVIEW,
        )

    def test_and_reports_all_operands_at_worst_level(self) -> None:
        decision = self.decide("GPL-2.0-only AND MIT AND LGPL-2.1-only")
        self.assertEqual(decision.verdict, Verdict.REVIEW)
        self.assertEqual(
            decision.reasons,
            ("GPL-2.0-only: copyleft requires review", "LGPL-2.1-only: copyleft requires review"),
        )


if __name__ == "__main__":
    unittest.main()
