import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_policy_eval_207 import (
    PolicyDecision,
    PolicyRule,
    TraceStep,
    evaluate_policy,
    parse_rules,
)

RULES = [
    {"name": "block-public-secrets", "effect": "deny", "when": {"visibility": "public", "kind": "secret"}},
    {"name": "admins", "effect": "allow", "when": {"role": ["admin", "owner"]}},
    {"name": "prod-readonly", "effect": "deny", "when": {"env": "prod", "write": True}},
    {"name": "everyone-reads", "effect": "allow", "when": {"write": False}},
]


class TestParseRules(unittest.TestCase):
    def test_preserves_order_and_sorts_conditions(self) -> None:
        rules = parse_rules(RULES)
        self.assertEqual([rule.name for rule in rules], [r["name"] for r in RULES])
        self.assertEqual(
            rules[0],
            PolicyRule(
                name="block-public-secrets",
                effect="deny",
                conditions=(("kind", ("secret",)), ("visibility", ("public",))),
            ),
        )
        self.assertEqual(rules[1].conditions, (("role", ("admin", "owner")),))

    def test_empty_and_generator_input(self) -> None:
        self.assertEqual(parse_rules([]), ())
        rules = parse_rules({"name": n, "effect": "allow"} for n in ("a", "b"))
        self.assertEqual([rule.name for rule in rules], ["a", "b"])
        self.assertEqual(rules[0].conditions, ())

    def test_strips_name_and_accepts_rule_instances(self) -> None:
        built = PolicyRule(name="built", effect="deny")
        rules = parse_rules([{"name": "  raw ", "effect": "allow"}, built])
        self.assertEqual([rule.name for rule in rules], ["raw", "built"])
        self.assertIs(rules[1], built)

    def test_malformed_records_raise(self) -> None:
        for record in (
            "allow everything",
            {"effect": "allow"},
            {"name": "  ", "effect": "allow"},
            {"name": 7, "effect": "allow"},
            {"name": "r"},
            {"name": "r", "effect": "ALLOW"},
            {"name": "r", "effect": "permit"},
            {"name": "r", "effect": "allow", "when": ["env"]},
            {"name": "r", "effect": "allow", "when": {"": "x"}},
            {"name": "r", "effect": "allow", "when": {3: "x"}},
            {"name": "r", "effect": "allow", "when": {"env": []}},
            {"name": "r", "effect": "allow", "when": {"env": 1.5}},
            {"name": "r", "effect": "allow", "when": {"env": None}},
            {"name": "r", "effect": "allow", "when": {"env": ["prod", {"x": 1}]}},
            {"name": "r", "effect": "allow", "priority": 1},
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                parse_rules([record])

    def test_duplicate_names_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate rule name 'a'"):
            parse_rules([{"name": "a", "effect": "allow"}, {"name": " a", "effect": "deny"}])

    def test_rule_is_frozen(self) -> None:
        (rule,) = parse_rules([{"name": "a", "effect": "allow"}])
        with self.assertRaises(FrozenInstanceError):
            rule.effect = "deny"  # type: ignore[misc]


class TestEvaluatePolicy(unittest.TestCase):
    def test_first_match_wins(self) -> None:
        decision = evaluate_policy(RULES, {"role": "admin", "visibility": "public", "kind": "secret"})
        self.assertEqual(decision.effect, "deny")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.matched_rule, "block-public-secrets")
        self.assertEqual(decision.matched_index, 0)
        self.assertEqual(len(decision.trace), 1)

    def test_trace_records_skipped_rules(self) -> None:
        decision = evaluate_policy(RULES, {"role": "dev", "env": "prod", "write": False})
        self.assertEqual(
            decision,
            PolicyDecision(
                effect="allow",
                matched_rule="everyone-reads",
                matched_index=3,
                trace=(
                    TraceStep(0, "block-public-secrets", False, "attribute 'kind' is missing"),
                    TraceStep(1, "admins", False, "role='dev', expected one of ['admin', 'owner']"),
                    TraceStep(2, "prod-readonly", False, "write=False, expected True"),
                    TraceStep(3, "everyone-reads", True, "all 1 condition(s) hold"),
                ),
            ),
        )
        self.assertTrue(decision.allowed)

    def test_membership_match(self) -> None:
        decision = evaluate_policy(RULES, {"role": "owner"})
        self.assertEqual((decision.effect, decision.matched_rule), ("allow", "admins"))

    def test_default_when_nothing_matches(self) -> None:
        decision = evaluate_policy(RULES, {"role": "dev"})
        self.assertEqual(decision.effect, "deny")
        self.assertIsNone(decision.matched_rule)
        self.assertIsNone(decision.matched_index)
        self.assertEqual([step.matched for step in decision.trace], [False] * 4)
        self.assertEqual(evaluate_policy(RULES, {}, default="allow").effect, "allow")

    def test_empty_rule_table_uses_default(self) -> None:
        self.assertEqual(evaluate_policy([], {"env": "prod"}), PolicyDecision("deny", None, None, ()))
        self.assertTrue(evaluate_policy([], {}, default="allow").allowed)

    def test_rule_without_conditions_matches_everything(self) -> None:
        rules = [{"name": "catch-all", "effect": "allow"}, {"name": "never", "effect": "deny"}]
        decision = evaluate_policy(rules, {})
        self.assertEqual(decision.matched_rule, "catch-all")
        self.assertEqual(decision.trace, (TraceStep(0, "catch-all", True, "no conditions"),))

    def test_strict_type_comparison(self) -> None:
        rules = [
            {"name": "flag", "effect": "allow", "when": {"level": True}},
            {"name": "number", "effect": "allow", "when": {"level": 1}},
        ]
        self.assertEqual(evaluate_policy(rules, {"level": 1}).matched_rule, "number")
        self.assertEqual(evaluate_policy(rules, {"level": True}).matched_rule, "flag")
        self.assertIsNone(evaluate_policy(rules, {"level": "1"}).matched_rule)

    def test_integer_boundary_values(self) -> None:
        rules = [{"name": "zero", "effect": "allow", "when": {"tier": 0}}]
        self.assertTrue(evaluate_policy(rules, {"tier": 0}).allowed)
        self.assertFalse(evaluate_policy(rules, {"tier": -1}).allowed)
        self.assertFalse(evaluate_policy(rules, {"tier": False}).allowed)

    def test_extra_attributes_are_ignored(self) -> None:
        rules = [{"name": "prod", "effect": "allow", "when": {"env": "prod"}}]
        self.assertTrue(evaluate_policy(rules, {"env": "prod", "team": "core"}).allowed)

    def test_accepts_parsed_rules_and_generators(self) -> None:
        parsed = parse_rules(RULES)
        attributes = {"env": "prod", "write": True}
        self.assertEqual(evaluate_policy(parsed, attributes), evaluate_policy(RULES, attributes))
        self.assertEqual(evaluate_policy(iter(RULES), attributes).matched_rule, "prod-readonly")

    def test_deterministic_regardless_of_condition_order(self) -> None:
        forward = [{"name": "r", "effect": "deny", "when": {"a": "x", "b": "y"}}]
        backward = [{"name": "r", "effect": "deny", "when": {"b": "y", "a": "x"}}]
        attributes = {"b": "nope"}
        self.assertEqual(evaluate_policy(forward, attributes), evaluate_policy(backward, attributes))
        self.assertEqual(evaluate_policy(forward, attributes).trace[0].reason, "attribute 'a' is missing")

    def test_invalid_default_raises(self) -> None:
        for bad in ("", "Allow", "maybe", None, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate_policy([], {}, default=bad)  # type: ignore[arg-type]

    def test_default_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_policy([], {}, "allow")  # type: ignore[misc]

    def test_invalid_attributes_raise(self) -> None:
        for bad in (None, ["env", "prod"], {"": "x"}, {1: "x"}, {"env": None}, {"env": ["prod"]}, {"n": 1.0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate_policy(RULES, bad)  # type: ignore[arg-type]

    def test_invalid_rules_raise(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_policy([{"name": "ok", "effect": "allow"}, {"name": "bad"}], {})

    def test_decision_is_frozen(self) -> None:
        decision = evaluate_policy([], {})
        with self.assertRaises(FrozenInstanceError):
            decision.effect = "allow"  # type: ignore[misc]


class TestExplain(unittest.TestCase):
    def test_explains_matched_rule(self) -> None:
        decision = evaluate_policy(RULES, {"role": "admin"})
        self.assertEqual(
            decision.explain(),
            "0. block-public-secrets: skip (attribute 'kind' is missing)\n"
            "1. admins: match (all 1 condition(s) hold)\n"
            "=> allow (rule 'admins')",
        )

    def test_explains_default(self) -> None:
        self.assertEqual(evaluate_policy([], {}).explain(), "=> deny (default, no rule matched)")


if __name__ == "__main__":
    unittest.main()
