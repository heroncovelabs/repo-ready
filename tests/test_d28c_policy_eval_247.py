import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_policy_eval_247 import (
    Decision,
    PolicyRule,
    RuleTrace,
    evaluate_policy,
    parse_rules,
)

RULES = [
    {"id": "deny-public-secrets", "effect": "deny", "conditions": {"visibility": "public", "kind": "secret"}},
    {"id": "allow-owner", "effect": "allow", "conditions": {"role": ["owner", "admin"]}},
    {"id": "allow-read", "effect": "allow", "conditions": {"action": "read"}},
]


class TestEvaluatePolicy(unittest.TestCase):
    def test_first_match_wins(self) -> None:
        resource = {"visibility": "public", "kind": "secret", "role": "owner", "action": "read"}
        decision = evaluate_policy(RULES, resource)
        self.assertEqual(decision.effect, "deny")
        self.assertEqual(decision.rule_id, "deny-public-secrets")
        self.assertFalse(decision.allowed)
        self.assertEqual(len(decision.trace), 1)

    def test_trace_records_skipped_rules_in_order(self) -> None:
        resource = {"visibility": "private", "kind": "secret", "role": "viewer", "action": "read"}
        decision = evaluate_policy(RULES, resource)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.rule_id, "allow-read")
        self.assertEqual(
            decision.trace,
            (
                RuleTrace("deny-public-secrets", "deny", False, "visibility='private' does not equal 'public'"),
                RuleTrace("allow-owner", "allow", False, "role='viewer' does not equal one of ['owner', 'admin']"),
                RuleTrace("allow-read", "allow", True, "all conditions hold: action"),
            ),
        )

    def test_conditions_checked_in_sorted_order(self) -> None:
        rules = [{"id": "r", "effect": "allow", "conditions": {"zone": "eu", "app": "api"}}]
        decision = evaluate_policy(rules, {"zone": "us", "app": "web"})
        self.assertEqual(decision.trace[0].reason, "app='web' does not equal 'api'")

    def test_membership_condition(self) -> None:
        decision = evaluate_policy(RULES, {"role": "admin"})
        self.assertEqual(decision.rule_id, "allow-owner")

    def test_missing_attribute_does_not_match(self) -> None:
        decision = evaluate_policy(RULES[2:], {})
        self.assertEqual(decision.trace[0].reason, "attribute 'action' is missing")
        self.assertEqual(decision.effect, "deny")
        self.assertIsNone(decision.rule_id)

    def test_empty_rules_use_default(self) -> None:
        self.assertEqual(evaluate_policy([], {"a": 1}), Decision("deny", None, ()))
        self.assertEqual(evaluate_policy([], {}, default="allow").effect, "allow")

    def test_rule_without_conditions_matches_everything(self) -> None:
        rules = [{"id": "catch-all", "effect": "allow"}, {"id": "never", "effect": "deny"}]
        decision = evaluate_policy(rules, {})
        self.assertEqual(decision.rule_id, "catch-all")
        self.assertEqual(decision.trace, (RuleTrace("catch-all", "allow", True, "no conditions"),))

    def test_none_and_int_values(self) -> None:
        rules = [
            {"id": "unowned", "effect": "deny", "conditions": {"owner": None}},
            {"id": "level-zero", "effect": "allow", "conditions": {"level": 0}},
        ]
        self.assertEqual(evaluate_policy(rules, {"owner": None, "level": 0}).rule_id, "unowned")
        self.assertEqual(evaluate_policy(rules, {"owner": "bob", "level": 0}).rule_id, "level-zero")

    def test_bool_and_int_do_not_match(self) -> None:
        rules = [{"id": "flag", "effect": "allow", "conditions": {"enabled": True}}]
        self.assertIsNone(evaluate_policy(rules, {"enabled": 1}).rule_id)
        self.assertEqual(evaluate_policy(rules, {"enabled": True}).rule_id, "flag")
        rules = [{"id": "one", "effect": "allow", "conditions": {"n": 1}}]
        self.assertIsNone(evaluate_policy(rules, {"n": True}).rule_id)

    def test_accepts_policy_rule_objects_and_generators(self) -> None:
        rules = (r for r in [PolicyRule("r1", "allow", (("env", ("dev", "test")),))])
        self.assertEqual(evaluate_policy(rules, {"env": "test"}).rule_id, "r1")

    def test_deterministic(self) -> None:
        resource = {"role": "owner", "action": "read"}
        first = evaluate_policy(RULES, resource)
        second = evaluate_policy(RULES, dict(reversed(list(resource.items()))))
        self.assertEqual(first, second)

    def test_explain(self) -> None:
        decision = evaluate_policy(RULES, {"visibility": "private", "role": "owner"})
        self.assertEqual(
            decision.explain(),
            "deny-public-secrets (deny): skip - attribute 'kind' is missing\n"
            "allow-owner (allow): match - all conditions hold: role\n"
            "decision: allow (rule allow-owner)",
        )
        self.assertEqual(
            evaluate_policy([], {}).explain(),
            "decision: deny (default, no rule matched)",
        )

    def test_default_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_policy([], {}, "allow")  # type: ignore[misc]

    def test_results_are_frozen(self) -> None:
        decision = evaluate_policy(RULES, {"action": "read"})
        with self.assertRaises(FrozenInstanceError):
            decision.effect = "deny"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            decision.trace[0].matched = True  # type: ignore[misc]


class TestParseRules(unittest.TestCase):
    def test_normalises_and_preserves_order(self) -> None:
        rules = parse_rules(
            [
                {"id": " b ", "effect": "deny", "conditions": {"z": "1", "a": ["x", "y"]}},
                {"id": "a", "effect": "allow"},
            ]
        )
        self.assertEqual(
            rules,
            (
                PolicyRule("b", "deny", (("a", ("x", "y")), ("z", ("1",)))),
                PolicyRule("a", "allow", ()),
            ),
        )

    def test_empty_table(self) -> None:
        self.assertEqual(parse_rules([]), ())

    def test_invalid_rules_raise(self) -> None:
        cases = [
            ["not a mapping"],
            [{"effect": "allow"}],
            [{"id": "  ", "effect": "allow"}],
            [{"id": 7, "effect": "allow"}],
            [{"id": "r", "effect": "permit"}],
            [{"id": "r"}],
            [{"id": "r", "effect": "allow", "extra": 1}],
            [{"id": "r", "effect": "allow", "conditions": ["a"]}],
            [{"id": "r", "effect": "allow", "conditions": {"": "x"}}],
            [{"id": "r", "effect": "allow", "conditions": {"a": []}}],
            [{"id": "r", "effect": "allow", "conditions": {"a": 1.5}}],
            [{"id": "r", "effect": "allow", "conditions": {"a": ["x", {"y": 1}]}}],
            [{"id": "r", "effect": "allow", "conditions": {"a": "x", " a ": "y"}}],
            [{"id": "r", "effect": "allow"}, {"id": "r", "effect": "deny"}],
            [PolicyRule("r", "maybe")],
            [PolicyRule("r", "allow", ("bad",))],  # type: ignore[arg-type]
        ]
        for rules in cases:
            with self.subTest(rules=rules), self.assertRaises(ValueError):
                parse_rules(rules)

    def test_non_iterable_tables_raise(self) -> None:
        for rules in ("rules", {"id": "r", "effect": "allow"}):
            with self.subTest(rules=rules), self.assertRaises(ValueError):
                parse_rules(rules)  # type: ignore[arg-type]


class TestInvalidEvaluationInputs(unittest.TestCase):
    def test_invalid_resource_raises(self) -> None:
        for resource in (None, ["a"], {"": "x"}, {3: "x"}, {"a": [1]}, {"a": 2.5}, {"a": 1, " a ": 2}):
            with self.subTest(resource=resource), self.assertRaises(ValueError):
                evaluate_policy(RULES, resource)  # type: ignore[arg-type]

    def test_invalid_default_raises(self) -> None:
        for default in ("", "permit", None):
            with self.subTest(default=default), self.assertRaises(ValueError):
                evaluate_policy([], {}, default=default)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
