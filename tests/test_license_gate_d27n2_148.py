import unittest

from repo_ready.license_gate_d27n2_148 import (
    ALLOW,
    DENY,
    REVIEW,
    AndNode,
    LicenseExpressionError,
    LicensePolicy,
    LicenseRef,
    OrNode,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed=["MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denied=["AGPL-3.0-only", "GPL-2.0-only"],
    review=["LGPL-2.1-only", "MPL-2.0"],
)


def decide(expression: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(expression, policy).decision


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(tree, OrNode)
        self.assertEqual(tree.children[0], LicenseRef("MIT"))
        self.assertIsInstance(tree.children[1], AndNode)

    def test_parentheses_override_precedence(self) -> None:
        tree = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertIsInstance(tree, AndNode)
        self.assertIsInstance(tree.children[0], OrNode)

    def test_with_attaches_exception_to_single_id(self) -> None:
        tree = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(tree, LicenseRef("GPL-2.0-only", "Classpath-exception-2.0"))

    def test_operators_are_case_insensitive(self) -> None:
        self.assertIsInstance(parse_expression("mit or apache-2.0"), OrNode)
        self.assertIsInstance(parse_expression("mit and apache-2.0"), AndNode)
        self.assertEqual(
            parse_expression("GPL-2.0-only with Classpath-exception-2.0"),
            LicenseRef("GPL-2.0-only", "Classpath-exception-2.0"),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_syntax_error(self, expression: str) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(expression)

    def test_empty_expression(self) -> None:
        self.assert_syntax_error("")
        self.assert_syntax_error("   ")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_syntax_error("(MIT OR Apache-2.0")
        self.assert_syntax_error("MIT OR Apache-2.0)")

    def test_dangling_operator(self) -> None:
        self.assert_syntax_error("MIT AND")
        self.assert_syntax_error("OR MIT")
        self.assert_syntax_error("MIT OR OR BSD-3-Clause")

    def test_unknown_operator_fails_closed(self) -> None:
        self.assert_syntax_error("MIT XOR Apache-2.0")
        self.assert_syntax_error("MIT && Apache-2.0")

    def test_with_without_exception_or_on_group(self) -> None:
        self.assert_syntax_error("GPL-2.0-only WITH")
        self.assert_syntax_error("(MIT OR BSD-3-Clause) WITH Classpath-exception-2.0")
        self.assert_syntax_error("MIT WITH GCC-exception-3.1 WITH Other")

    def test_malformed_identifier_and_non_string(self) -> None:
        self.assert_syntax_error("MIT;")
        self.assert_syntax_error("()")
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestExpressionPolicy(unittest.TestCase):
    def test_nested_and_or_precedence_decides_correctly(self) -> None:
        # AND binds tighter: (MIT AND AGPL) is deny, so OR falls back to MIT.
        self.assertEqual(decide("MIT OR AGPL-3.0-only AND MIT"), ALLOW)
        # (AGPL AND MIT) is deny; OR with an unlisted id is still deny.
        self.assertEqual(decide("(AGPL-3.0-only AND MIT) OR UNKNOWN-1.0"), DENY)
        # Parentheses change grouping: AGPL OR MIT is allow, then AND MIT is allow.
        self.assertEqual(decide("(AGPL-3.0-only OR MIT) AND MIT"), ALLOW)
        self.assertEqual(decide("AGPL-3.0-only AND (MIT OR Apache-2.0)"), DENY)

    def test_or_takes_best_and_takes_worst(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only OR WTFPL"), DENY)
        self.assertEqual(decide("AGPL-3.0-only OR MPL-2.0"), REVIEW)
        self.assertEqual(decide("MPL-2.0 OR MIT"), ALLOW)
        self.assertEqual(decide("MPL-2.0 AND MIT"), REVIEW)
        self.assertEqual(decide("MPL-2.0 AND WTFPL"), DENY)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowed=["MIT"], denied=["MIT"])
        self.assertEqual(decide("MIT", policy), DENY)

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(decide("WTFPL"), DENY)

    def test_case_insensitive_matching(self) -> None:
        self.assertEqual(decide("mit"), ALLOW)
        self.assertEqual(decide("agpl-3.0-ONLY"), DENY)

    def test_with_whole_listed_allows_though_base_denied(self) -> None:
        self.assertEqual(
            decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW
        )

    def test_with_whole_not_listed_falls_back_to_base_license(self) -> None:
        # GPL-2.0-only is denied on its own; the unlisted exception does not rescue it.
        self.assertEqual(decide("GPL-2.0-only WITH GCC-exception-3.1"), DENY)
        # MPL-2.0 is review on its own; an unlisted exception keeps it at review.
        self.assertEqual(decide("MPL-2.0 WITH Some-exception"), REVIEW)
        policy = LicensePolicy(review=["MPL-2.0"])
        self.assertEqual(decide("MPL-2.0 WITH Some-exception", policy), REVIEW)

    def test_with_whole_entry_on_denylist_overrides_base(self) -> None:
        policy = LicensePolicy(
            allowed=["GPL-2.0-only"],
            denied=["GPL-2.0-only WITH Classpath-exception-2.0"],
        )
        self.assertEqual(
            decide("GPL-2.0-only WITH Classpath-exception-2.0", policy), DENY
        )
        self.assertEqual(decide("GPL-2.0-only", policy), ALLOW)


class TestComponentAndPolicyGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "version": "1", "license": "MIT"}], POLICY
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")

    def test_denied_component_fails_gate(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "2", "license": "AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertEqual([c.name for c in report.denied], ["b"])
        self.assertEqual(report.components[0].decision, ALLOW)
        self.assertEqual(report.components[1].decision, DENY)

    def test_review_component_is_not_a_pass(self) -> None:
        report = evaluate_inventory(
            [{"name": "c", "version": "3", "license": "LGPL-2.1-only"}], POLICY
        )
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual([c.name for c in report.review], ["c"])

    def test_malformed_license_denied_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "bad", "version": "1", "license": "MIT OR"},
                {"name": "good", "version": "1", "license": "MIT"},
                {"name": "missing", "version": "1", "license": None},
                {"name": "blank", "version": "1", "license": "  "},
            ],
            POLICY,
        )
        decisions = {c.name: c for c in report.components}
        self.assertEqual(decisions["good"].decision, ALLOW)
        self.assertEqual(decisions["bad"].decision, DENY)
        self.assertIn("malformed license", decisions["bad"].reasons[0])
        self.assertEqual(decisions["missing"].decision, DENY)
        self.assertEqual(decisions["missing"].reasons, ("license missing",))
        self.assertEqual(decisions["blank"].decision, DENY)
        self.assertFalse(report.passed)

    def test_component_decision_carries_reasons(self) -> None:
        decision = evaluate_component(
            {"name": "x", "version": "1", "license": "WTFPL OR MIT"}, POLICY
        )
        self.assertEqual(decision.decision, ALLOW)
        self.assertTrue(any("WTFPL" in r for r in decision.reasons))

    def test_parser_still_raises_directly(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT XOR BSD", POLICY)


if __name__ == "__main__":
    unittest.main()
