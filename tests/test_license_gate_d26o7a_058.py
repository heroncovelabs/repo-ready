import unittest

from repo_ready.license_gate_d26o7a_058 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    decide_expression,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    gate_passes,
    parse_license_expression,
)

POLICY = LicensePolicy(
    allowed=["MIT", "Apache-2.0", "BSD-3-Clause"],
    denied=["AGPL-3.0-only", "GPL-2.0-only", "WTFPL-DENY"],
    review=["LGPL-2.1-only", "MPL-2.0"],
)


class TestParserPrecedence(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_license_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_license_expression("(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")
        self.assertEqual(
            node,
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), License("ISC"))),
                )
            ),
        )

    def test_deeply_nested_and_or_precedence(self) -> None:
        node = parse_license_expression("A OR ((B AND C) OR (D AND (E OR F)))")
        self.assertIsInstance(node, Or)
        self.assertEqual(node.children[0], License("A"))
        inner = node.children[1]
        self.assertIsInstance(inner, Or)
        self.assertEqual(inner.children[0], And((License("B"), License("C"))))

    def test_nested_precedence_evaluates_correctly(self) -> None:
        # MIT OR (AGPL AND MIT): OR keeps the best side -> allow.
        self.assertEqual(
            decide_expression(
                parse_license_expression("MIT OR (AGPL-3.0-only AND MIT)"), POLICY
            ),
            ALLOW,
        )
        # MIT OR AGPL AND MPL-2.0 == MIT OR (AGPL AND MPL-2.0) -> allow.
        # Without precedence it would be (MIT OR AGPL) AND MPL-2.0 -> review.
        self.assertEqual(
            decide_expression(
                parse_license_expression("MIT OR AGPL-3.0-only AND MPL-2.0"), POLICY
            ),
            ALLOW,
        )
        # MIT AND (AGPL OR WTFPL): both halves of the OR are denied -> deny.
        self.assertEqual(
            decide_expression(
                parse_license_expression("MIT AND (AGPL-3.0-only OR WTFPL)"), POLICY
            ),
            DENY,
        )


class TestWithExceptions(unittest.TestCase):
    def test_with_parses_into_exception_leaf(self) -> None:
        node = parse_license_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(
            node, License("GPL-2.0-only", "Classpath-exception-2.0")
        )

    def test_whole_with_pair_is_looked_up_first(self) -> None:
        policy = LicensePolicy(
            allowed=["GPL-2.0-only WITH Classpath-exception-2.0"],
            denied=["GPL-2.0-only"],
        )
        result = evaluate_expression(
            "GPL-2.0-only WITH Classpath-exception-2.0", policy
        )
        self.assertEqual(result.decision, ALLOW)
        self.assertEqual(
            evaluate_expression("GPL-2.0-only", policy).decision, DENY
        )

    def test_bare_license_decides_when_pair_unnamed(self) -> None:
        policy = LicensePolicy(allowed=["MIT"], denied=["GPL-2.0-only"])
        result = evaluate_expression(
            "GPL-2.0-only WITH Some-exception", policy
        )
        self.assertEqual(result.decision, DENY)
        self.assertEqual(result.leaves, ("GPL-2.0-ONLY=deny",))

    def test_with_requires_exception_id(self) -> None:
        for text in ("MIT WITH", "MIT WITH AND Apache-2.0", "MIT WITH (X)"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_license_expression(text)

    def test_with_applies_to_single_license_only(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_license_expression("MIT WITH X WITH Y")


class TestPolicyPassFail(unittest.TestCase):
    def test_allowed_license_passes(self) -> None:
        self.assertEqual(evaluate_expression("MIT", POLICY).decision, ALLOW)

    def test_denied_license_fails(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY).decision, DENY)

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(evaluate_expression("Unlisted-1.0", POLICY).decision, DENY)

    def test_review_license_needs_review(self) -> None:
        self.assertEqual(evaluate_expression("MPL-2.0", POLICY).decision, REVIEW)

    def test_denylist_wins_over_other_lists(self) -> None:
        policy = LicensePolicy(allowed=["X-1"], denied=["X-1"], review=["X-1"])
        self.assertEqual(evaluate_expression("X-1", policy).decision, DENY)

    def test_or_takes_best_side_so_agpl_or_unknown_is_denied(self) -> None:
        # One half forbidden and the other unknown must not pass.
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY).decision, DENY
        )

    def test_or_with_allowed_side_passes(self) -> None:
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only OR MIT", POLICY).decision, ALLOW
        )

    def test_and_takes_worst_side(self) -> None:
        self.assertEqual(
            evaluate_expression("MIT AND MPL-2.0", POLICY).decision, REVIEW
        )
        self.assertEqual(
            evaluate_expression("MIT AND AGPL-3.0-only", POLICY).decision, DENY
        )

    def test_case_insensitive_ids(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("agpl-3.0-ONLY", POLICY).decision, DENY)

    def test_inventory_per_component_decisions_sorted(self) -> None:
        components = [
            {"name": "zeta", "version": "1.0", "license": "MIT"},
            {"name": "alpha", "version": "2.0", "license": "AGPL-3.0-only"},
            {"name": "beta", "version": "0.1", "license": "MPL-2.0"},
        ]
        decisions = evaluate_inventory(components, POLICY)
        self.assertEqual([d.name for d in decisions], ["alpha", "beta", "zeta"])
        self.assertEqual([d.decision for d in decisions], [DENY, REVIEW, ALLOW])
        self.assertTrue(all(d.reason for d in decisions))

    def test_gate_fails_when_any_component_denied(self) -> None:
        result = gate_passes(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertFalse(result.passed)
        self.assertEqual([v.name for v in result.violations], ["b"])

    def test_gate_passes_when_all_allowed(self) -> None:
        result = gate_passes(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "Apache-2.0 OR MIT"}],
            POLICY,
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.violations, ())

    def test_gate_fails_on_review_component(self) -> None:
        result = gate_passes([{"name": "a", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(result.passed)

    def test_missing_license_denied_others_still_judged(self) -> None:
        decisions = evaluate_inventory(
            [
                {"name": "nolic"},
                {"name": "blank", "license": "   "},
                {"name": "good", "license": "MIT"},
            ],
            POLICY,
        )
        by_name = {d.name: d for d in decisions}
        self.assertEqual(by_name["nolic"].decision, DENY)
        self.assertIn("missing", by_name["nolic"].reason)
        self.assertEqual(by_name["blank"].decision, DENY)
        self.assertEqual(by_name["good"].decision, ALLOW)

    def test_malformed_license_denied_with_reason(self) -> None:
        decision = evaluate_component(
            {"name": "bad", "license": "MIT AND (Apache-2.0"}, POLICY
        )
        self.assertEqual(decision.decision, DENY)
        self.assertIn("malformed", decision.reason)

    def test_non_string_license_denied(self) -> None:
        decision = evaluate_component({"name": "x", "license": 42}, POLICY)
        self.assertEqual(decision.decision, DENY)


class TestSyntaxErrors(unittest.TestCase):
    def test_unbalanced_parentheses_rejected(self) -> None:
        for text in ("(MIT", "MIT)", "((MIT OR ISC)", "MIT OR (ISC))"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_license_expression(text)

    def test_empty_and_dangling_operators_rejected(self) -> None:
        for text in ("", "   ", "MIT AND", "OR MIT", "MIT OR", "()", "MIT AND OR ISC"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_license_expression(text)

    def test_unknown_operator_rejected(self) -> None:
        for text in ("MIT XOR ISC", "MIT NOT ISC", "MIT ISC"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_license_expression(text)

    def test_illegal_characters_rejected(self) -> None:
        for text in ("MIT;", "MIT & ISC", "MIT,ISC", "'MIT'"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_license_expression(text)

    def test_non_string_expression_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_license_expression(None)  # type: ignore[arg-type]

    def test_excessive_nesting_rejected(self) -> None:
        text = "(" * 200 + "MIT" + ")" * 200
        with self.assertRaises(LicenseExpressionError):
            parse_license_expression(text)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


if __name__ == "__main__":
    unittest.main()
