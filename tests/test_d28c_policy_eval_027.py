import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_policy_eval_027 import (
    Decision,
    Rule,
    TraceStep,
    evaluate_policy,
    parse_rules,
)

TABLE = [
    {"name": "block-guests", "effect": "deny", "when": {"role": "guest"}},
    {
        "name": "prod-admins",
        "effect": "allow",
        "when": {"env": "prod", "role": ["admin", "sre"]},
    },
    {"name": "any-dev", "effect": "allow", "when": {"env": "dev"}},
    {"name": "catch-all", "effect": "deny"},
]


class TestParseRules(unittest.TestCase):
    def test_preserves_order_and_sorts_conditions(self) -> None:
        rules = parse_rules(TABLE)
        self.assertEqual(
            [r.name for r in rules],
            ["block-guests", "prod-admins", "any-dev", "catch-all"],
        )
        self.assertEqual(
            rules[1].conditions,
            (("env", ("prod",)), ("role", ("admin", "sre"))),
        )
        self.assertEqual(rules[3].conditions, ())

    def test_empty_table(self) -> None:
        self.assertEqual(parse_rules([]), ())

    def test_deduplicates_accepted_values_keeping_order(self) -> None:
        (rule,) = parse_rules(
            [{"name": "r", "effect": "allow", "when": {"tier": ["b", "a", "b"]}}]
        )
        self.assertEqual(rule.conditions, (("tier", ("b", "a")),))

    def test_rules_are_frozen(self) -> None:
        (rule,) = parse_rules([{"name": "r", "effect": "allow"}])
        with self.assertRaises(FrozenInstanceError):
            rule.effect = "deny"  # type: ignore[misc]

    def test_rejects_malformed_records(self) -> None:
        bad_tables = [
            "not-a-table",
            {"name": "r", "effect": "allow"},
            ["not-a-mapping"],
            [{"effect": "allow"}],
            [{"name": "", "effect": "allow"}],
            [{"name": "   ", "effect": "allow"}],
            [{"name": 7, "effect": "allow"}],
            [{"name": "r"}],
            [{"name": "r", "effect": "ALLOW"}],
            [{"name": "r", "effect": "allow", "extra": 1}],
            [{"name": "r", "effect": "allow", "when": ["env"]}],
            [{"name": "r", "effect": "allow", "when": {"": "x"}}],
            [{"name": "r", "effect": "allow", "when": {"env": []}}],
            [{"name": "r", "effect": "allow", "when": {"env": ["a", 1]}}],
            [{"name": "r", "effect": "allow", "when": {"env": 3}}],
            [{"name": "r", "effect": "allow"}, {"name": "r", "effect": "deny"}],
        ]
        for table in bad_tables:
            with self.subTest(table=table), self.assertRaises(ValueError):
                parse_rules(table)  # type: ignore[arg-type]

    def test_error_names_offending_position(self) -> None:
        with self.assertRaisesRegex(ValueError, r"rule #1: duplicate rule name 'a'"):
            parse_rules([{"name": "a", "effect": "allow"}, {"name": "a", "effect": "deny"}])


class TestEvaluatePolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = parse_rules(TABLE)

    def test_first_match_wins(self) -> None:
        decision = evaluate_policy(self.rules, {"env": "prod", "role": "guest"})
        self.assertEqual(decision.effect, "deny")
        self.assertEqual(decision.rule, "block-guests")
        self.assertEqual(decision.index, 0)
        self.assertFalse(decision.allowed)
        self.assertEqual(len(decision.trace), 1)

    def test_trace_explains_each_skipped_rule(self) -> None:
        decision = evaluate_policy(self.rules, {"env": "prod", "role": "sre"})
        self.assertTrue(decision.allowed)
        self.assertEqual(
            decision.trace,
            (
                TraceStep(0, "block-guests", False, "attribute 'role' is 'sre', expected one of ['guest']"),
                TraceStep(1, "prod-admins", True, "all conditions satisfied"),
            ),
        )
        self.assertEqual(decision.explain(), "allow: rule #1 'prod-admins' matched first")

    def test_missing_attribute_reported(self) -> None:
        decision = evaluate_policy(self.rules, {"env": "staging"})
        self.assertEqual(
            [step.reason for step in decision.trace],
            [
                "attribute 'role' is missing",
                "attribute 'env' is 'staging', expected one of ['prod']",
                "attribute 'env' is 'staging', expected one of ['dev']",
                "rule has no conditions",
            ],
        )
        self.assertEqual(decision.rule, "catch-all")

    def test_unconditional_rule_matches_empty_attributes(self) -> None:
        decision = evaluate_policy(self.rules, {})
        self.assertEqual((decision.effect, decision.index), ("deny", 3))

    def test_empty_table_uses_default(self) -> None:
        self.assertEqual(
            evaluate_policy([], {"env": "dev"}),
            Decision(effect="deny", rule=None, index=None, trace=()),
        )
        allowed = evaluate_policy((), {}, default="allow")
        self.assertTrue(allowed.allowed)
        self.assertEqual(allowed.explain(), "allow: no rule matched; default effect applied")

    def test_no_match_records_full_trace(self) -> None:
        rules = parse_rules(TABLE[:3])
        decision = evaluate_policy(rules, {"env": "qa", "role": "admin"}, default="allow")
        self.assertEqual(decision.effect, "allow")
        self.assertIsNone(decision.rule)
        self.assertEqual([step.index for step in decision.trace], [0, 1, 2])
        self.assertFalse(any(step.matched for step in decision.trace))

    def test_extra_attributes_are_ignored(self) -> None:
        decision = evaluate_policy(self.rules, {"env": "dev", "role": "dev", "team": "x"})
        self.assertEqual(decision.rule, "any-dev")

    def test_values_are_case_sensitive(self) -> None:
        decision = evaluate_policy(self.rules, {"env": "Dev", "role": "Guest"})
        self.assertEqual(decision.rule, "catch-all")

    def test_deterministic_regardless_of_condition_order(self) -> None:
        forward = parse_rules([{"name": "r", "effect": "allow", "when": {"a": "1", "b": "2"}}])
        backward = parse_rules([{"name": "r", "effect": "allow", "when": {"b": "2", "a": "1"}}])
        self.assertEqual(forward, backward)
        attrs = {"a": "0", "b": "0"}
        self.assertEqual(evaluate_policy(forward, attrs), evaluate_policy(backward, attrs))
        self.assertEqual(
            evaluate_policy(forward, attrs).trace[0].reason,
            "attribute 'a' is '0', expected one of ['1']",
        )

    def test_accepts_generator_of_rules(self) -> None:
        decision = evaluate_policy((rule for rule in self.rules), {"env": "dev"})
        self.assertEqual(decision.rule, "any-dev")

    def test_rejects_invalid_inputs(self) -> None:
        cases = [
            (self.rules, {"env": 1}, "deny"),
            (self.rules, {"": "x"}, "deny"),
            (self.rules, [("env", "dev")], "deny"),
            (self.rules, {"env": "dev"}, "maybe"),
            ([{"name": "raw", "effect": "allow"}], {}, "deny"),
        ]
        for rules, attributes, default in cases:
            with self.subTest(attributes=attributes, default=default):
                with self.assertRaises(ValueError):
                    evaluate_policy(rules, attributes, default=default)  # type: ignore[arg-type]

    def test_rule_can_be_built_directly(self) -> None:
        rule = Rule(name="direct", effect="allow", conditions=(("env", ("dev",)),))
        self.assertTrue(evaluate_policy([rule], {"env": "dev"}).allowed)


if __name__ == "__main__":
    unittest.main()
