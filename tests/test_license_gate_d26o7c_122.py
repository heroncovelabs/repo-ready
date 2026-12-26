import unittest

from repo_ready.license_gate_d26o7c_122 import (
    AndExpr,
    Decision,
    License,
    LicenseExpressionError,
    LicensePolicy,
    OrExpr,
    evaluate,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denylist={"AGPL-3.0-only", "GPL-2.0-only"},
    copyleft_review={"LGPL-2.1-only", "MPL-2.0"},
)


def _allow_only(*identifiers):
    allowed = set(identifiers)
    return lambda term: Decision.ALLOW if str(term) in allowed else Decision.DENY


class TestParsing(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT "), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpr((License("MIT"), AndExpr((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            AndExpr((OrExpr((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("((MIT AND (Apache-2.0 OR BSD-3-Clause)) OR ISC)")
        self.assertEqual(
            node,
            OrExpr(
                (
                    AndExpr(
                        (License("MIT"), OrExpr((License("Apache-2.0"), License("BSD-3-Clause"))))
                    ),
                    License("ISC"),
                )
            ),
        )
        self.assertEqual(str(node), "(MIT AND (Apache-2.0 OR BSD-3-Clause)) OR ISC")

    def test_with_binds_tighter_than_and(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT"),
            AndExpr((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_or_later_and_license_ref(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ OR LicenseRef-Custom"),
            OrExpr((License("GPL-2.0+"), License("LicenseRef-Custom"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, expression: str, fragment: str) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression(expression)
        self.assertIn(fragment, str(caught.exception))

    def test_unknown_operator(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")

    def test_lowercase_operator_is_unknown(self) -> None:
        self.assertRejected("MIT or Apache-2.0", "unknown operator 'or'")

    def test_symbolic_operator(self) -> None:
        self.assertRejected("MIT & Apache-2.0", "unexpected character '&'")

    def test_empty_expression(self) -> None:
        self.assertRejected("   ", "empty expression")

    def test_dangling_operator(self) -> None:
        self.assertRejected("MIT AND", "expected license identifier, got end of expression")

    def test_leading_operator(self) -> None:
        self.assertRejected("OR MIT", "expected license identifier, got 'OR'")

    def test_unbalanced_parentheses(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0", "expected ')'")
        self.assertRejected("MIT)", "unexpected ')'")
        self.assertRejected("()", "expected license identifier, got ')'")

    def test_with_requires_single_license(self) -> None:
        self.assertRejected("(MIT OR ISC) WITH Classpath-exception-2.0", "WITH must follow")
        self.assertRejected("(MIT) WITH Classpath-exception-2.0", "WITH must follow")

    def test_with_requires_exception(self) -> None:
        self.assertRejected("GPL-2.0-only WITH", "expected license exception")
        self.assertRejected("GPL-2.0-only WITH WITH x", "expected license exception")

    def test_error_reports_position(self) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression("MIT XOR ISC")
        self.assertEqual(caught.exception.position, 4)
        self.assertIsInstance(caught.exception, ValueError)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_expression(None)


class TestEvaluate(unittest.TestCase):
    def test_precedence_changes_outcome(self) -> None:
        classify = _allow_only("MIT")
        self.assertEqual(
            evaluate(parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only"), classify),
            Decision.ALLOW,
        )
        self.assertEqual(
            evaluate(parse_expression("(MIT OR Apache-2.0) AND GPL-3.0-only"), classify),
            Decision.DENY,
        )

    def test_or_picks_best_and_and_picks_worst(self) -> None:
        node = parse_expression("MPL-2.0 OR (MIT AND AGPL-3.0-only)")
        self.assertEqual(evaluate(node, POLICY.classify), Decision.REVIEW)


class TestPolicyClassify(unittest.TestCase):
    def test_exception_term_overrides_bare_license(self) -> None:
        self.assertEqual(POLICY.classify(License("GPL-2.0-only")), Decision.DENY)
        self.assertEqual(
            POLICY.classify(License("GPL-2.0-only", "Classpath-exception-2.0")), Decision.ALLOW
        )

    def test_unlisted_exception_falls_back_to_bare_license(self) -> None:
        self.assertEqual(POLICY.classify(License("MIT", "Some-exception")), Decision.ALLOW)
        self.assertEqual(
            POLICY.classify(License("GPL-2.0-only", "Autoconf-exception-2.0")), Decision.DENY
        )

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(POLICY.classify(License("WTFPL")), Decision.DENY)

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(POLICY.classify(License("mit")), Decision.ALLOW)

    def test_denylist_wins_over_other_lists(self) -> None:
        policy = LicensePolicy(allowlist={"MIT"}, denylist={"MIT"}, copyleft_review={"MIT"})
        self.assertEqual(policy.classify(License("MIT")), Decision.DENY)


class TestInventoryGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "click", "license": "BSD-3-Clause OR GPL-2.0-only"},
                {"name": "jdk-lib", "license": "GPL-2.0-only WITH Classpath-exception-2.0"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [Decision.ALLOW] * 3)
        self.assertEqual(report.decisions[0].reason, "allowed by policy")

    def test_denied_and_review_components_fail(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "server", "license": "MIT AND AGPL-3.0-only"},
                {"name": "lib", "license": "LGPL-2.1-only OR WTFPL"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(
            [(d.name, str(d.decision)) for d in report.decisions],
            [("ok", "allow"), ("server", "deny"), ("lib", "review")],
        )
        self.assertEqual([d.name for d in report.denied], ["server"])
        self.assertEqual([d.name for d in report.needs_review], ["lib"])
        self.assertEqual(report.denied[0].reason, "denied or unlisted: AGPL-3.0-only")
        self.assertEqual(report.needs_review[0].reason, "requires copyleft review: LGPL-2.1-only")

    def test_malformed_expression_fails_closed(self) -> None:
        report = evaluate_inventory([{"name": "odd", "license": "MIT XOR ISC"}], POLICY)
        decision = report.decisions[0]
        self.assertEqual(decision.decision, Decision.DENY)
        self.assertIn("invalid expression: unknown operator 'XOR'", decision.reason)
        self.assertFalse(report.passed)

    def test_malformed_component_fails_closed(self) -> None:
        report = evaluate_inventory([{"name": "nolicense"}, "junk"], POLICY)
        self.assertEqual(
            [(d.name, d.decision, d.reason) for d in report.decisions],
            [
                ("nolicense", Decision.DENY, "missing license expression"),
                ("<component 1>", Decision.DENY, "missing license expression"),
            ],
        )

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
