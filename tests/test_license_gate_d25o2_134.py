import unittest
from dataclasses import FrozenInstanceError

from repo_ready.license_gate_d25o2_134 import (
    ALLOWED,
    DENIED,
    REVIEW,
    UNLISTED,
    ComponentDecision,
    Compound,
    License,
    SpdxSyntaxError,
    evaluate_expression,
    evaluate_gate,
    parse_expression,
)

MIT_ONLY = {"allow": ["MIT"]}


class TestParsePrecedence(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only")
        self.assertEqual(
            tree,
            Compound(
                "OR",
                License("MIT"),
                Compound("AND", License("Apache-2.0"), License("GPL-3.0-only")),
            ),
        )

    def test_and_before_or_on_the_left(self) -> None:
        tree = parse_expression("MIT AND Apache-2.0 OR GPL-3.0-only")
        self.assertEqual(
            tree,
            Compound(
                "OR",
                Compound("AND", License("MIT"), License("Apache-2.0")),
                License("GPL-3.0-only"),
            ),
        )

    def test_chained_and_is_left_associative(self) -> None:
        tree = parse_expression("A AND B AND C")
        self.assertEqual(
            tree,
            Compound("AND", Compound("AND", License("A"), License("B")), License("C")),
        )

    def test_parentheses_override_precedence(self) -> None:
        tree = parse_expression("(MIT OR Apache-2.0) AND GPL-3.0-only")
        self.assertEqual(
            tree,
            Compound(
                "AND",
                Compound("OR", License("MIT"), License("Apache-2.0")),
                License("GPL-3.0-only"),
            ),
        )

    def test_nested_parentheses(self) -> None:
        tree = parse_expression("((MIT))")
        self.assertEqual(tree, License("MIT"))

    def test_with_exception_attaches_to_its_license(self) -> None:
        tree = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            tree,
            Compound(
                "OR",
                License("GPL-2.0-only", "Classpath-exception-2.0"),
                License("MIT"),
            ),
        )

    def test_whitespace_is_ignored(self) -> None:
        self.assertEqual(parse_expression("  ( MIT )  "), License("MIT"))


class TestParseErrors(unittest.TestCase):
    def test_non_string_is_rejected(self) -> None:
        for value in (None, 3, ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(value)

    def test_empty_or_blank_is_rejected(self) -> None:
        for value in ("", "   ", "\t"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(SpdxSyntaxError, "empty"):
                    parse_expression(value)

    def test_dangling_operators(self) -> None:
        for value in ("MIT AND", "MIT OR", "MIT WITH", "AND MIT", "OR MIT"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(value)

    def test_unbalanced_parentheses(self) -> None:
        for value in ("(MIT", "MIT)", "((MIT OR Apache-2.0)", "()"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(value)

    def test_unknown_operator_is_rejected(self) -> None:
        for value in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT & Apache-2.0"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(value)

    def test_operator_as_exception_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("GPL-2.0-only WITH AND")

    def test_invalid_identifier_is_rejected(self) -> None:
        for value in ("MIT@", "MIT,Apache-2.0", "'MIT'"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(value)

    def test_syntax_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(SpdxSyntaxError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_allowed_single_license(self) -> None:
        self.assertEqual(evaluate_expression("MIT", MIT_ONLY), ALLOWED)

    def test_and_needs_both_branches(self) -> None:
        self.assertEqual(evaluate_expression("MIT AND GPL-2.0-only", MIT_ONLY), UNLISTED)

    def test_or_needs_one_branch(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR GPL-2.0-only", MIT_ONLY), ALLOWED)

    def test_precedence_in_evaluation(self) -> None:
        # Parsed as MIT OR (Apache-2.0 AND GPL-3.0-only): MIT alone satisfies it.
        self.assertEqual(evaluate_expression("MIT OR Apache-2.0 AND GPL-3.0-only", MIT_ONLY), ALLOWED)
        # Parsed as (MIT OR Apache-2.0) AND GPL-3.0-only: GPL-3.0-only is unlisted.
        self.assertEqual(evaluate_expression("(MIT OR Apache-2.0) AND GPL-3.0-only", MIT_ONLY), UNLISTED)

    def test_parentheses_satisfied_when_all_listed(self) -> None:
        policy = {"allow": ["MIT", "GPL-3.0-only"]}
        self.assertEqual(evaluate_expression("(MIT OR Apache-2.0) AND GPL-3.0-only", policy), ALLOWED)

    def test_with_exception_is_judged_by_license_id(self) -> None:
        policy = {"allow": ["GPL-2.0-only"]}
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy), ALLOWED
        )

    def test_denied_when_no_choice_is_allowed(self) -> None:
        policy = {"allow": ["MIT"], "deny": ["GPL-3.0-only"]}
        self.assertEqual(evaluate_expression("GPL-3.0-only", policy), DENIED)

    def test_or_with_denied_branch_is_still_allowed(self) -> None:
        policy = {"allow": ["MIT"], "deny": ["GPL-3.0-only"]}
        self.assertEqual(evaluate_expression("MIT OR GPL-3.0-only", policy), ALLOWED)

    def test_copyleft_review_wins_over_denial(self) -> None:
        policy = {
            "allow": ["MIT"],
            "deny": ["GPL-3.0-only"],
            "copyleft_review": ["AGPL-3.0-only"],
        }
        self.assertEqual(evaluate_expression("GPL-3.0-only AND AGPL-3.0-only", policy), REVIEW)

    def test_copyleft_review_when_not_cleared(self) -> None:
        policy = {"allow": ["MIT"], "copyleft_review": ["LGPL-2.1-only"]}
        self.assertEqual(evaluate_expression("LGPL-2.1-only", policy), REVIEW)

    def test_copyleft_review_cleared_by_allowed_choice(self) -> None:
        policy = {"allow": ["MIT"], "copyleft_review": ["LGPL-2.1-only"]}
        self.assertEqual(evaluate_expression("MIT OR LGPL-2.1-only", policy), ALLOWED)

    def test_empty_policy_leaves_everything_unlisted(self) -> None:
        self.assertEqual(evaluate_expression("MIT", {}), UNLISTED)

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_expression("MIT OR", MIT_ONLY)

    def test_malformed_policy_raises(self) -> None:
        bad_policies = (
            "MIT",
            {"allow": "MIT"},
            {"allow": [""]},
            {"deny": [3]},
            {"copyleft_review": None},
        )
        for policy in bad_policies:
            with self.subTest(policy=policy):
                with self.assertRaises(SpdxSyntaxError):
                    evaluate_expression("MIT", policy)


class TestEvaluateGate(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = {
            "allow": ["MIT", "Apache-2.0"],
            "deny": ["GPL-3.0-only"],
            "copyleft_review": ["LGPL-2.1-only"],
        }

    def test_one_decision_per_component_in_order(self) -> None:
        components = [
            {"name": "alpha", "license": "MIT"},
            {"name": "beta", "license": "GPL-3.0-only"},
            {"name": "gamma", "license": "LGPL-2.1-only"},
            {"name": "delta", "license": "BSD-3-Clause"},
        ]
        decisions = evaluate_gate(components, self.policy)
        self.assertEqual([decision.name for decision in decisions], ["alpha", "beta", "gamma", "delta"])
        self.assertEqual(
            [decision.status for decision in decisions],
            [ALLOWED, DENIED, REVIEW, UNLISTED],
        )

    def test_decision_fields(self) -> None:
        decisions = evaluate_gate([{"name": "beta", "license": " GPL-3.0-only "}], self.policy)
        self.assertEqual(
            decisions,
            [
                ComponentDecision(
                    "beta",
                    "GPL-3.0-only",
                    DENIED,
                    "license 'GPL-3.0-only' is on the denylist",
                )
            ],
        )

    def test_unlisted_reason(self) -> None:
        decisions = evaluate_gate([{"name": "delta", "license": "BSD-3-Clause"}], self.policy)
        self.assertEqual(decisions[0].reason, "license 'BSD-3-Clause' is not on the allowlist")

    def test_expression_component(self) -> None:
        decisions = evaluate_gate([{"name": "mix", "license": "MIT OR GPL-3.0-only"}], self.policy)
        self.assertEqual(decisions[0].status, ALLOWED)

    def test_with_exception_component_uses_license_id(self) -> None:
        # GPL-2.0-only is not in the policy here, so the WITH clause alone is unlisted.
        decisions = evaluate_gate(
            [{"name": "exc", "license": "GPL-2.0-only WITH Classpath-exception-2.0"}], self.policy
        )
        self.assertEqual(decisions[0].status, UNLISTED)
        self.assertEqual(decisions[0].license, "GPL-2.0-only WITH Classpath-exception-2.0")

    def test_empty_inventory_gives_no_decisions(self) -> None:
        self.assertEqual(evaluate_gate([], self.policy), [])
        self.assertEqual(evaluate_gate((), self.policy), [])

    def test_tuple_inventory_is_accepted(self) -> None:
        decisions = evaluate_gate(({"name": "alpha", "license": "MIT"},), self.policy)
        self.assertEqual(decisions[0].status, ALLOWED)

    def test_non_sequence_inventory_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_gate({"name": "alpha", "license": "MIT"}, self.policy)

    def test_malformed_component_is_rejected(self) -> None:
        bad_components = (
            "alpha",
            {"license": "MIT"},
            {"name": "", "license": "MIT"},
            {"name": "alpha"},
            {"name": "alpha", "license": "  "},
            {"name": "alpha", "license": "MIT AND"},
        )
        for component in bad_components:
            with self.subTest(component=component):
                with self.assertRaises(SpdxSyntaxError):
                    evaluate_gate([component], self.policy)

    def test_bad_policy_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_gate([{"name": "alpha", "license": "MIT"}], ["MIT"])

    def test_decision_to_dict(self) -> None:
        decision = ComponentDecision("alpha", "MIT", ALLOWED, "ok")
        self.assertEqual(
            decision.to_dict(),
            {"name": "alpha", "license": "MIT", "status": ALLOWED, "reason": "ok"},
        )

    def test_decision_is_frozen(self) -> None:
        decision = ComponentDecision("alpha", "MIT", ALLOWED, "ok")
        with self.assertRaises(FrozenInstanceError):
            decision.status = DENIED  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
