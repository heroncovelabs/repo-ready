import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_policy_eval_107 import (
    Condition,
    Decision,
    PolicyError,
    Rule,
    TraceStep,
    evaluate,
    explain,
    parse_rules,
)

TABLE = [
    {"id": "deny-public-secrets", "effect": "deny", "when": [
        {"attribute": "visibility", "op": "eq", "value": "public"},
        {"attribute": "classification", "op": "in", "value": ["secret", "restricted"]},
    ]},
    {"id": "allow-small", "effect": "allow", "when": [
        {"attribute": "size_mb", "op": "le", "value": 100},
    ]},
    {"id": "allow-owner", "effect": "allow", "when": [
        {"attribute": "owner", "op": "exists"},
    ]},
]


class TestEvaluate(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = parse_rules(TABLE)

    def test_first_match_wins_with_trace(self) -> None:
        decision = evaluate(
            self.rules,
            {"visibility": "public", "classification": "secret", "size_mb": 1},
        )
        self.assertEqual(decision.effect, "deny")
        self.assertEqual(decision.rule_id, "deny-public-secrets")
        self.assertFalse(decision.allowed)
        self.assertEqual(
            decision.trace,
            (TraceStep("deny-public-secrets", True, "all conditions hold"),),
        )

    def test_later_rule_matches_after_skips(self) -> None:
        decision = evaluate(self.rules, {"visibility": "private", "size_mb": 500, "owner": "ops"})
        self.assertEqual(decision.effect, "allow")
        self.assertEqual(decision.rule_id, "allow-owner")
        self.assertEqual(
            decision.trace,
            (
                TraceStep("deny-public-secrets", False, "visibility='private' eq 'public'"),
                TraceStep("allow-small", False, "size_mb=500 le 100"),
                TraceStep("allow-owner", True, "all conditions hold"),
            ),
        )

    def test_default_applies_when_nothing_matches(self) -> None:
        decision = evaluate(self.rules, {"size_mb": 101})
        self.assertEqual(decision.effect, "deny")
        self.assertIsNone(decision.rule_id)
        self.assertEqual([step.matched for step in decision.trace], [False, False, False])
        self.assertEqual(decision.trace[-1].reason, "owner is absent")
        self.assertEqual(evaluate(self.rules, {}, default="allow").effect, "allow")

    def test_empty_rule_table(self) -> None:
        self.assertEqual(evaluate([], {}), Decision("deny", None, ()))
        self.assertEqual(evaluate((), {"a": 1}, default="allow"), Decision("allow", None, ()))

    def test_rule_without_conditions_matches_everything(self) -> None:
        rules = parse_rules([{"id": "catch-all", "effect": "allow"}])
        decision = evaluate(rules, {})
        self.assertEqual(decision.rule_id, "catch-all")
        self.assertEqual(decision.trace, (TraceStep("catch-all", True, "no conditions"),))

    def test_numeric_boundaries(self) -> None:
        cases = {
            "lt": {99: True, 100: False},
            "le": {100: True, 101: False},
            "gt": {101: True, 100: False},
            "ge": {100: True, 99: False},
        }
        for op, expectations in cases.items():
            rule = Rule("r", "allow", (Condition("n", op, 100),))
            for value, expected in expectations.items():
                with self.subTest(op=op, value=value):
                    self.assertEqual(evaluate([rule], {"n": value}).allowed, expected)
        float_rule = Rule("r", "allow", (Condition("n", "le", 0.5),))
        self.assertTrue(evaluate([float_rule], {"n": 0.5}).allowed)

    def test_ordering_against_non_numeric_attribute_does_not_match(self) -> None:
        rule = Rule("r", "allow", (Condition("n", "gt", 0),))
        for value in ("5", True):
            with self.subTest(value=value):
                decision = evaluate([rule], {"n": value})
                self.assertFalse(decision.allowed)
                self.assertIn("is not numeric", decision.trace[0].reason)

    def test_bool_is_not_conflated_with_int(self) -> None:
        rule = Rule("r", "allow", (Condition("flag", "eq", True),))
        self.assertFalse(evaluate([rule], {"flag": 1}).allowed)
        self.assertTrue(evaluate([rule], {"flag": True}).allowed)
        in_rule = Rule("r", "allow", (Condition("n", "in", (0, 1)),))
        self.assertFalse(evaluate([in_rule], {"n": False}).allowed)
        self.assertTrue(evaluate([in_rule], {"n": 0}).allowed)

    def test_ne_not_in_and_exists_false(self) -> None:
        rules = (
            Rule("ne", "deny", (Condition("env", "ne", "prod"),)),
            Rule("not-in", "allow", (Condition("region", "not_in", ("cn", "ru")),)),
        )
        self.assertEqual(evaluate(rules, {"env": "dev"}).rule_id, "ne")
        self.assertEqual(evaluate(rules, {"env": "prod", "region": "us"}).rule_id, "not-in")
        self.assertIsNone(evaluate(rules, {"env": "prod", "region": "cn"}).rule_id)
        absent = Rule("absent", "deny", (Condition("owner", "exists", False),))
        self.assertEqual(evaluate([absent], {}).rule_id, "absent")
        self.assertIsNone(evaluate([absent], {"owner": "x"}).rule_id)

    def test_missing_attribute_fails_comparison(self) -> None:
        rule = Rule("r", "allow", (Condition("env", "ne", "prod"),))
        decision = evaluate([rule], {})
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.trace[0].reason, "env is absent")

    def test_deterministic_and_input_not_mutated(self) -> None:
        attributes = {"size_mb": 5, "visibility": "public"}
        first = evaluate(self.rules, attributes)
        second = evaluate(list(self.rules), dict(reversed(list(attributes.items()))))
        self.assertEqual(first, second)
        self.assertEqual(attributes, {"size_mb": 5, "visibility": "public"})

    def test_accepts_generator_of_rules(self) -> None:
        decision = evaluate((rule for rule in self.rules), {"owner": "a"})
        self.assertEqual(decision.rule_id, "allow-owner")

    def test_invalid_attributes_raise(self) -> None:
        for bad in (None, [("a", 1)], {"": 1}, {1: "x"}, {"a": None}, {"a": [1]}):
            with self.subTest(bad=bad), self.assertRaises(PolicyError):
                evaluate(self.rules, bad)  # type: ignore[arg-type]

    def test_invalid_default_and_rules_raise(self) -> None:
        with self.assertRaises(PolicyError):
            evaluate(self.rules, {}, default="maybe")
        with self.assertRaises(PolicyError):
            evaluate([{"id": "x", "effect": "allow"}], {})  # type: ignore[list-item]

    def test_default_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            evaluate(self.rules, {}, "allow")  # type: ignore[misc]


class TestParseRules(unittest.TestCase):
    def test_parses_and_normalizes(self) -> None:
        (rule,) = parse_rules(
            [{"id": " r1 ", "effect": "allow", "when": [{"attribute": " tier ", "op": "in", "value": ["a", "b"]}]}]
        )
        self.assertEqual(rule, Rule("r1", "allow", (Condition("tier", "in", ("a", "b")),)))

    def test_preserves_table_order(self) -> None:
        records = [{"id": name, "effect": "deny"} for name in ("z", "a", "m")]
        self.assertEqual([rule.rule_id for rule in parse_rules(records)], ["z", "a", "m"])

    def test_empty_input(self) -> None:
        self.assertEqual(parse_rules([]), ())

    def test_exists_value_defaults_to_true(self) -> None:
        (rule,) = parse_rules([{"id": "r", "effect": "allow", "when": [{"attribute": "a", "op": "exists"}]}])
        self.assertEqual(rule.conditions, (Condition("a", "exists", True),))

    def test_malformed_records_raise(self) -> None:
        bad_records = [
            "not-a-mapping",
            {"effect": "allow"},
            {"id": "  ", "effect": "allow"},
            {"id": 7, "effect": "allow"},
            {"id": "r"},
            {"id": "r", "effect": "ALLOW"},
            {"id": "r", "effect": "allow", "extra": 1},
            {"id": "r", "effect": "allow", "when": {"attribute": "a"}},
            {"id": "r", "effect": "allow", "when": ["bad"]},
            {"id": "r", "effect": "allow", "when": [{"attribute": "a", "op": "eq"}]},
            {"id": "r", "effect": "allow", "when": [{"attribute": "a", "op": "eq", "value": 1, "x": 2}]},
            {"id": "r", "effect": "allow", "when": [{"attribute": "", "op": "eq", "value": 1}]},
            {"id": "r", "effect": "allow", "when": [{"attribute": "a", "op": "regex", "value": "x"}]},
        ]
        for record in bad_records:
            with self.subTest(record=record), self.assertRaises(PolicyError):
                parse_rules([record])  # type: ignore[list-item]

    def test_duplicate_ids_raise(self) -> None:
        with self.assertRaisesRegex(PolicyError, "duplicate rule id 'r'"):
            parse_rules([{"id": "r", "effect": "allow"}, {"id": " r", "effect": "deny"}])

    def test_policy_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_rules([{"id": "r", "effect": "nope"}])


class TestConditionValidation(unittest.TestCase):
    def test_invalid_condition_values_raise(self) -> None:
        cases = [
            ("in", []),
            ("in", "abc"),
            ("not_in", [None]),
            ("exists", "yes"),
            ("lt", "10"),
            ("ge", True),
            ("eq", None),
            ("ne", [1]),
        ]
        for op, value in cases:
            with self.subTest(op=op, value=value), self.assertRaises(PolicyError):
                Condition("a", op, value)  # type: ignore[arg-type]

    def test_rule_validation(self) -> None:
        with self.assertRaises(PolicyError):
            Rule("r", "allow", ("not-a-condition",))  # type: ignore[arg-type]
        with self.assertRaises(PolicyError):
            Rule("r", "allow", Condition("a", "eq", 1))  # type: ignore[arg-type]

    def test_dataclasses_are_frozen(self) -> None:
        rule = Rule("r", "allow")
        with self.assertRaises(FrozenInstanceError):
            rule.effect = "deny"  # type: ignore[misc]
        decision = evaluate([rule], {})
        with self.assertRaises(FrozenInstanceError):
            decision.effect = "deny"  # type: ignore[misc]


class TestExplain(unittest.TestCase):
    def test_explains_matched_rule(self) -> None:
        rules = parse_rules(TABLE)
        decision = evaluate(rules, {"visibility": "private", "size_mb": 10})
        self.assertEqual(
            explain(decision),
            "ALLOW by rule allow-small\n"
            "  [skip] deny-public-secrets: visibility='private' eq 'public'\n"
            "  [match] allow-small: all conditions hold\n",
        )

    def test_explains_default(self) -> None:
        self.assertEqual(explain(evaluate([], {})), "DENY by default\n")


if __name__ == "__main__":
    unittest.main()
