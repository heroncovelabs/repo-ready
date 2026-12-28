import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_policy_eval_147 import (
    ALLOW,
    DENY,
    Condition,
    Evaluation,
    PolicyEvalError,
    Rule,
    TraceStep,
    evaluate,
    explain,
    make_rule,
)


class TestCondition(unittest.TestCase):
    def test_eq_and_ne(self) -> None:
        eq = Condition("env", "eq", "prod")
        ne = Condition("env", "ne", "prod")
        self.assertTrue(eq.matches({"env": "prod"}))
        self.assertFalse(eq.matches({"env": "dev"}))
        self.assertFalse(ne.matches({"env": "prod"}))
        self.assertTrue(ne.matches({"env": "dev"}))

    def test_bool_does_not_equal_int(self) -> None:
        self.assertFalse(Condition("n", "eq", 1).matches({"n": True}))
        self.assertTrue(Condition("flag", "eq", True).matches({"flag": True}))
        self.assertFalse(Condition("flag", "eq", True).matches({"flag": 1}))

    def test_in_and_not_in(self) -> None:
        inside = Condition("region", "in", ("eu", "us"))
        outside = Condition("region", "not_in", ("eu", "us"))
        self.assertTrue(inside.matches({"region": "us"}))
        self.assertFalse(inside.matches({"region": "ap"}))
        self.assertFalse(outside.matches({"region": "us"}))
        self.assertTrue(outside.matches({"region": "ap"}))

    def test_ordering_boundaries(self) -> None:
        self.assertTrue(Condition("size", "lt", 10).matches({"size": 9}))
        self.assertFalse(Condition("size", "lt", 10).matches({"size": 10}))
        self.assertTrue(Condition("size", "le", 10).matches({"size": 10}))
        self.assertFalse(Condition("size", "gt", 10).matches({"size": 10}))
        self.assertTrue(Condition("size", "ge", 10).matches({"size": 10}))
        self.assertTrue(Condition("size", "ge", 2.5).matches({"size": 3}))

    def test_ordering_rejects_non_numbers(self) -> None:
        self.assertFalse(Condition("size", "gt", 1).matches({"size": "99"}))
        self.assertFalse(Condition("size", "gt", 0).matches({"size": True}))

    def test_contains_string_and_sequence(self) -> None:
        self.assertTrue(Condition("path", "contains", "/tmp").matches({"path": "/tmp/x"}))
        self.assertFalse(Condition("path", "contains", "/var").matches({"path": "/tmp/x"}))
        self.assertTrue(Condition("tags", "contains", "pii").matches({"tags": ["a", "pii"]}))
        self.assertFalse(Condition("tags", "contains", "pii").matches({"tags": ["a"]}))
        self.assertFalse(Condition("tags", "contains", "1").matches({"tags": [1]}))

    def test_contains_bool_is_not_int_inside_list(self) -> None:
        self.assertFalse(Condition("flags", "contains", True).matches({"flags": [1]}))
        self.assertTrue(Condition("flags", "contains", True).matches({"flags": [1, True]}))

    def test_in_bool_is_not_int(self) -> None:
        self.assertFalse(Condition("n", "in", (1, 2)).matches({"n": True}))
        self.assertFalse(Condition("n", "in", (True,)).matches({"n": 1}))

    def test_contains_non_string_on_string_is_false(self) -> None:
        self.assertFalse(Condition("path", "contains", "1").matches({"path": 123}))

    def test_missing_attribute(self) -> None:
        self.assertFalse(Condition("env", "eq", "prod").matches({}))
        self.assertFalse(Condition("size", "gt", 1).matches({}))
        self.assertFalse(Condition("env", "in", ("prod",)).matches({}))
        self.assertTrue(Condition("env", "ne", "prod").matches({}))
        self.assertTrue(Condition("env", "not_in", ("prod",)).matches({}))

    def test_null_value_equality(self) -> None:
        self.assertTrue(Condition("owner", "eq", None).matches({"owner": None}))
        self.assertFalse(Condition("owner", "eq", None).matches({"owner": "x"}))

    def test_describe(self) -> None:
        self.assertEqual(Condition("env", "eq", "prod").describe(), "env eq 'prod'")

    def test_invalid_attribute(self) -> None:
        for bad in ("", "   ", 3, None):
            with self.subTest(bad=bad), self.assertRaises(PolicyEvalError):
                Condition(bad, "eq", 1)  # type: ignore[arg-type]

    def test_unknown_operator(self) -> None:
        with self.assertRaises(PolicyEvalError):
            Condition("env", "like", "prod")

    def test_membership_requires_non_empty_tuple(self) -> None:
        for bad in ((), ["a"], "a"):
            with self.subTest(bad=bad), self.assertRaises(PolicyEvalError):
                Condition("env", "in", bad)

    def test_membership_items_must_be_scalars(self) -> None:
        with self.assertRaises(PolicyEvalError):
            Condition("env", "in", ("a", ["b"]))

    def test_ordering_requires_finite_number(self) -> None:
        for bad in ("3", True, None, float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(PolicyEvalError):
                Condition("size", "lt", bad)

    def test_value_must_be_scalar(self) -> None:
        with self.assertRaises(PolicyEvalError):
            Condition("env", "eq", ["prod"])
        with self.assertRaises(PolicyEvalError):
            Condition("env", "eq", float("nan"))
        with self.assertRaises(PolicyEvalError):
            Condition("tags", "contains", {"a": 1})

    def test_condition_is_frozen(self) -> None:
        condition = Condition("env", "eq", "prod")
        with self.assertRaises(FrozenInstanceError):
            condition.value = "dev"  # type: ignore[misc]


class TestRule(unittest.TestCase):
    def test_empty_conditions_match_everything(self) -> None:
        self.assertTrue(Rule(ALLOW).matches({}))
        self.assertTrue(Rule(DENY).matches({"anything": 1}))

    def test_all_conditions_must_hold(self) -> None:
        rule = Rule(
            DENY,
            (Condition("env", "eq", "prod"), Condition("size", "gt", 5)),
            name="big-prod",
        )
        self.assertTrue(rule.matches({"env": "prod", "size": 6}))
        self.assertFalse(rule.matches({"env": "prod", "size": 5}))
        self.assertFalse(rule.matches({"env": "dev", "size": 6}))

    def test_invalid_effect(self) -> None:
        for bad in ("permit", "", "ALLOW", None):
            with self.subTest(bad=bad), self.assertRaises(PolicyEvalError):
                Rule(bad)  # type: ignore[arg-type]

    def test_conditions_must_be_tuple_of_conditions(self) -> None:
        with self.assertRaises(PolicyEvalError):
            Rule(ALLOW, [Condition("env", "eq", "prod")])  # type: ignore[arg-type]
        with self.assertRaises(PolicyEvalError):
            Rule(ALLOW, ("env",))  # type: ignore[arg-type]

    def test_name_must_be_string(self) -> None:
        with self.assertRaises(PolicyEvalError):
            Rule(ALLOW, (), name=3)  # type: ignore[arg-type]

    def test_make_rule_accepts_generator(self) -> None:
        rule = make_rule(DENY, (Condition("a", "eq", 1) for _ in range(2)), name="r")
        self.assertEqual(len(rule.conditions), 2)
        self.assertEqual(rule.name, "r")

    def test_make_rule_rejects_bad_conditions(self) -> None:
        for bad in ("abc", {"a": 1}, 5, [1]):
            with self.subTest(bad=bad), self.assertRaises(PolicyEvalError):
                make_rule(ALLOW, bad)  # type: ignore[arg-type]


class TestEvaluate(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = [
            make_rule(DENY, [Condition("env", "eq", "prod"), Condition("public", "eq", True)], name="no-public-prod"),
            make_rule(ALLOW, [Condition("env", "in", ("prod", "staging"))], name="allow-known-env"),
            make_rule(DENY, name="catch-all"),
        ]

    def test_first_match_wins(self) -> None:
        result = evaluate(self.rules, {"env": "prod", "public": True})
        self.assertEqual(result.effect, DENY)
        self.assertEqual(result.rule_index, 0)
        self.assertEqual(result.rule_name, "no-public-prod")
        self.assertFalse(result.used_default)
        self.assertEqual(len(result.trace), 1)

    def test_later_rule_when_earlier_does_not_match(self) -> None:
        result = evaluate(self.rules, {"env": "prod", "public": False})
        self.assertEqual(result.effect, ALLOW)
        self.assertEqual(result.rule_index, 1)
        self.assertEqual(
            result.trace,
            (
                TraceStep(index=0, rule_name="no-public-prod", effect=DENY, matched=False),
                TraceStep(index=1, rule_name="allow-known-env", effect=ALLOW, matched=True),
            ),
        )

    def test_trace_stops_at_decisive_rule(self) -> None:
        result = evaluate(self.rules, {"env": "staging", "public": True})
        self.assertEqual([step.index for step in result.trace], [0, 1])

    def test_catch_all_rule(self) -> None:
        result = evaluate(self.rules, {"env": "dev"})
        self.assertEqual(result.effect, DENY)
        self.assertEqual(result.rule_index, 2)
        self.assertEqual(result.rule_name, "catch-all")
        self.assertEqual(len(result.trace), 3)

    def test_default_when_nothing_matches(self) -> None:
        rules = self.rules[:2]
        result = evaluate(rules, {"env": "dev"})
        self.assertEqual(result.effect, DENY)
        self.assertIsNone(result.rule_index)
        self.assertEqual(result.rule_name, "")
        self.assertTrue(result.used_default)
        self.assertEqual(len(result.trace), 2)

    def test_default_allow_is_respected(self) -> None:
        result = evaluate([], {}, default=ALLOW)
        self.assertEqual(result.effect, ALLOW)
        self.assertTrue(result.used_default)
        self.assertEqual(result.trace, ())

    def test_empty_rules_default_deny(self) -> None:
        result = evaluate([], {"env": "prod"})
        self.assertEqual(result, Evaluation(effect=DENY, rule_index=None, rule_name="", used_default=True, trace=()))

    def test_generator_of_rules(self) -> None:
        result = evaluate((r for r in self.rules), {"env": "staging"})
        self.assertEqual(result.rule_name, "allow-known-env")

    def test_missing_attribute_falls_through(self) -> None:
        result = evaluate(self.rules, {})
        self.assertEqual(result.rule_name, "catch-all")

    def test_deterministic_repeat(self) -> None:
        attrs = {"env": "prod", "public": True}
        self.assertEqual(evaluate(self.rules, attrs), evaluate(self.rules, dict(attrs)))

    def test_invalid_default(self) -> None:
        for bad in ("maybe", "", None):
            with self.subTest(bad=bad), self.assertRaises(PolicyEvalError):
                evaluate(self.rules, {}, default=bad)  # type: ignore[arg-type]

    def test_invalid_attributes(self) -> None:
        with self.assertRaises(PolicyEvalError):
            evaluate(self.rules, ["env"])  # type: ignore[arg-type]
        with self.assertRaises(PolicyEvalError):
            evaluate(self.rules, {"": 1})
        with self.assertRaises(PolicyEvalError):
            evaluate(self.rules, {3: 1})  # type: ignore[dict-item]

    def test_invalid_rules(self) -> None:
        with self.assertRaises(PolicyEvalError):
            evaluate("deny", {})  # type: ignore[arg-type]
        with self.assertRaises(PolicyEvalError):
            evaluate(None, {})  # type: ignore[arg-type]
        with self.assertRaises(PolicyEvalError):
            evaluate([Rule(ALLOW), "deny"], {})  # type: ignore[list-item]

    def test_rules_not_iterable(self) -> None:
        with self.assertRaises(PolicyEvalError):
            evaluate(42, {})  # type: ignore[arg-type]


class TestExplain(unittest.TestCase):
    def test_explains_first_match(self) -> None:
        rules = [
            make_rule(DENY, [Condition("env", "eq", "prod")], name="block-prod"),
            make_rule(ALLOW, name="fallback"),
        ]
        text = explain(evaluate(rules, {"env": "prod"}))
        self.assertEqual(
            text,
            "block-prod (deny): matched\ndecision deny by block-prod",
        )

    def test_explains_default(self) -> None:
        rules = [make_rule(ALLOW, [Condition("env", "eq", "dev")], name="dev-only")]
        text = explain(evaluate(rules, {"env": "prod"}))
        self.assertEqual(
            text,
            "dev-only (allow): did not match\nno rule matched; default deny",
        )

    def test_unnamed_rule_uses_index(self) -> None:
        rules = [make_rule(ALLOW, [Condition("env", "eq", "dev")]), make_rule(DENY)]
        text = explain(evaluate(rules, {"env": "prod"}))
        self.assertEqual(
            text,
            "rule 0 (allow): did not match\nrule 1 (deny): matched\ndecision deny by rule 1",
        )

    def test_explain_empty_table(self) -> None:
        self.assertEqual(explain(evaluate([], {})), "no rule matched; default deny")


if __name__ == "__main__":
    unittest.main()
