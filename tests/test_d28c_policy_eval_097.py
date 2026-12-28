import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_policy_eval_097 import (
    ALLOW,
    DENY,
    Condition,
    Decision,
    PolicyEvalError,
    PolicyTable,
    Rule,
    TraceStep,
    evaluate,
    evaluate_many,
    parse_condition,
    parse_rule,
    parse_table,
    validate_attributes,
)

TABLE_RECORD = {
    "default": "deny",
    "rules": [
        {"id": "block-banned", "effect": "deny", "when": [{"attribute": "banned", "operator": "eq", "value": True}]},
        {
            "id": "admins",
            "effect": "allow",
            "when": [{"attribute": "role", "operator": "in", "value": ["admin", "owner"]}],
        },
        {
            "id": "public-docs",
            "effect": "allow",
            "when": [
                {"attribute": "path", "operator": "prefix", "value": "docs/"},
                {"attribute": "size", "operator": "le", "value": 1024},
            ],
        },
    ],
}


class ConditionTest(unittest.TestCase):
    def check(self, condition, attributes):
        return condition.check(attributes)[0]

    def test_equality_operators(self):
        self.assertTrue(self.check(Condition("env", "eq", "prod"), {"env": "prod"}))
        self.assertFalse(self.check(Condition("env", "eq", "prod"), {"env": "dev"}))
        self.assertTrue(self.check(Condition("env", "ne", "prod"), {"env": "dev"}))
        self.assertFalse(self.check(Condition("env", "ne", "prod"), {}))

    def test_bool_is_distinct_from_int(self):
        self.assertFalse(self.check(Condition("flag", "eq", 1), {"flag": True}))
        self.assertFalse(self.check(Condition("flag", "in", (0, 1)), {"flag": False}))
        self.assertTrue(self.check(Condition("flag", "eq", True), {"flag": True}))
        self.assertTrue(self.check(Condition("n", "eq", 1), {"n": 1.0}))

    def test_set_operators(self):
        self.assertTrue(self.check(Condition("r", "in", ("a", "b")), {"r": "b"}))
        self.assertFalse(self.check(Condition("r", "not_in", ("a", "b")), {"r": "a"}))
        self.assertTrue(self.check(Condition("r", "not_in", ("a",)), {"r": "z"}))

    def test_list_values_are_normalized_to_tuple(self):
        self.assertEqual(Condition("r", "in", ["a"]).value, ("a",))

    def test_presence_operators(self):
        self.assertTrue(self.check(Condition("x", "exists"), {"x": ""}))
        self.assertFalse(self.check(Condition("x", "exists"), {}))
        self.assertTrue(self.check(Condition("x", "missing"), {}))
        self.assertFalse(self.check(Condition("x", "missing"), {"x": 0}))

    def test_prefix_requires_string_attribute(self):
        self.assertTrue(self.check(Condition("p", "prefix", "a/"), {"p": "a/b"}))
        self.assertTrue(self.check(Condition("p", "prefix", ""), {"p": ""}))
        self.assertFalse(self.check(Condition("p", "prefix", "1"), {"p": 12}))

    def test_order_operators_at_boundaries(self):
        attrs = {"n": 10}
        self.assertFalse(self.check(Condition("n", "lt", 10), attrs))
        self.assertTrue(self.check(Condition("n", "le", 10), attrs))
        self.assertFalse(self.check(Condition("n", "gt", 10), attrs))
        self.assertTrue(self.check(Condition("n", "ge", 10), attrs))
        self.assertTrue(self.check(Condition("n", "gt", 9.5), attrs))

    def test_order_operators_ignore_non_numbers(self):
        self.assertFalse(self.check(Condition("n", "lt", 10), {"n": "5"}))
        self.assertFalse(self.check(Condition("n", "ge", 0), {"n": True}))

    def test_reason_text(self):
        self.assertEqual(
            Condition("n", "lt", 3).check({"n": 1}), (True, "n=1 lt 3 is true")
        )
        self.assertEqual(Condition("n", "lt", 3).check({}), (False, "n is missing"))

    def test_invalid_conditions(self):
        cases = [
            ("", "eq", "x"),
            ("   ", "eq", "x"),
            (5, "eq", "x"),
            ("a", "regex", "x"),
            ("a", "exists", "x"),
            ("a", "in", ()),
            ("a", "in", "abc"),
            ("a", "in", ("ok", ["nested"])),
            ("a", "prefix", 3),
            ("a", "lt", "3"),
            ("a", "lt", True),
            ("a", "eq", None),
            ("a", "eq", ["x"]),
        ]
        for attribute, operator, value in cases:
            with self.subTest(attribute=attribute, operator=operator, value=value):
                with self.assertRaises(PolicyEvalError):
                    Condition(attribute, operator, value)

    def test_frozen(self):
        with self.assertRaises(FrozenInstanceError):
            Condition("a", "exists").attribute = "b"


class RuleAndTableTest(unittest.TestCase):
    def test_invalid_rules(self):
        with self.assertRaises(PolicyEvalError):
            Rule("", ALLOW)
        with self.assertRaises(PolicyEvalError):
            Rule("r", "permit")
        with self.assertRaises(PolicyEvalError):
            Rule("r", ALLOW, ("not a condition",))

    def test_rule_conditions_list_normalized(self):
        rule = Rule("r", ALLOW, [Condition("a", "exists")])
        self.assertEqual(rule.conditions, (Condition("a", "exists"),))

    def test_invalid_tables(self):
        with self.assertRaises(PolicyEvalError):
            PolicyTable(("rule",))
        with self.assertRaises(PolicyEvalError):
            PolicyTable((), "maybe")
        with self.assertRaisesRegex(PolicyEvalError, "duplicate rule_id 'r'"):
            PolicyTable((Rule("r", ALLOW), Rule("r", DENY)))

    def test_default_effect_is_deny(self):
        self.assertEqual(PolicyTable().default_effect, DENY)


class EvaluateTest(unittest.TestCase):
    def setUp(self):
        self.table = parse_table(TABLE_RECORD)

    def test_first_match_wins_and_trace_stops(self):
        decision = evaluate(self.table, {"role": "admin", "banned": True})
        self.assertEqual(decision.effect, DENY)
        self.assertEqual(decision.matched_rule, "block-banned")
        self.assertEqual(
            decision.trace, (TraceStep("block-banned", True, "banned=True eq True is true"),)
        )
        self.assertFalse(decision.allowed)

    def test_later_rule_matches_with_full_trace(self):
        decision = evaluate(self.table, {"role": "owner"})
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.matched_rule, "admins")
        self.assertEqual(
            decision.trace,
            (
                TraceStep("block-banned", False, "banned is missing"),
                TraceStep("admins", True, "role='owner' in ('admin', 'owner') is true"),
            ),
        )

    def test_all_conditions_must_hold(self):
        ok = evaluate(self.table, {"path": "docs/a.md", "size": 1024})
        self.assertEqual(ok.matched_rule, "public-docs")
        self.assertEqual(
            ok.trace[-1].reason,
            "path='docs/a.md' prefix 'docs/' is true; size=1024 le 1024 is true",
        )
        too_big = evaluate(self.table, {"path": "docs/a.md", "size": 1025})
        self.assertIsNone(too_big.matched_rule)
        self.assertEqual(too_big.trace[-1], TraceStep("public-docs", False, "size=1025 le 1024 is false"))

    def test_default_applies_when_nothing_matches(self):
        decision = evaluate(self.table, {})
        self.assertEqual(decision, Decision(DENY, None, decision.trace))
        self.assertEqual([step.rule_id for step in decision.trace], ["block-banned", "admins", "public-docs"])
        self.assertTrue(all(not step.matched for step in decision.trace))

    def test_empty_table_uses_default(self):
        self.assertEqual(evaluate(PolicyTable(), {"a": 1}), Decision(DENY, None, ()))
        self.assertEqual(evaluate(PolicyTable((), ALLOW), {}), Decision(ALLOW, None, ()))

    def test_unconditional_rule_matches_everything(self):
        table = PolicyTable((Rule("catch-all", ALLOW),))
        self.assertEqual(
            evaluate(table, {}), Decision(ALLOW, "catch-all", (TraceStep("catch-all", True, "no conditions"),))
        )

    def test_explain(self):
        decision = evaluate(self.table, {"role": "admin"})
        self.assertEqual(
            decision.explain(),
            "block-banned: skip (banned is missing)\n"
            "admins: match (role='admin' in ('admin', 'owner') is true)\n"
            "decision: allow by rule admins",
        )
        self.assertEqual(evaluate(PolicyTable(), {}).explain(), "decision: deny by default")

    def test_deterministic(self):
        attrs = {"size": 1, "path": "docs/x", "role": "guest"}
        reordered = {"role": "guest", "path": "docs/x", "size": 1}
        self.assertEqual(evaluate(self.table, attrs), evaluate(self.table, reordered))

    def test_evaluate_many_preserves_order(self):
        decisions = evaluate_many(self.table, [{"role": "admin"}, {}, {"banned": True}])
        self.assertEqual([d.effect for d in decisions], [ALLOW, DENY, DENY])
        self.assertEqual([d.matched_rule for d in decisions], ["admins", None, "block-banned"])
        self.assertEqual(evaluate_many(self.table, []), ())

    def test_invalid_evaluate_inputs(self):
        with self.assertRaises(PolicyEvalError):
            evaluate(TABLE_RECORD, {})
        with self.assertRaises(PolicyEvalError):
            evaluate(self.table, [("role", "admin")])
        with self.assertRaises(PolicyEvalError):
            evaluate(self.table, {"": "x"})
        with self.assertRaises(PolicyEvalError):
            evaluate(self.table, {"role": ["admin"]})
        with self.assertRaises(PolicyEvalError):
            evaluate(self.table, {"role": None})


class ValidateAttributesTest(unittest.TestCase):
    def test_returns_sorted_copy(self):
        source = {"b": 2, "a": "x", "c": False}
        result = validate_attributes(source)
        self.assertEqual(list(result), ["a", "b", "c"])
        self.assertIsNot(result, source)

    def test_empty(self):
        self.assertEqual(validate_attributes({}), {})

    def test_rejects_non_string_keys(self):
        with self.assertRaises(PolicyEvalError):
            validate_attributes({1: "x"})


class ParseTest(unittest.TestCase):
    def test_parse_table_round_trip(self):
        table = parse_table(TABLE_RECORD)
        self.assertEqual([rule.rule_id for rule in table.rules], ["block-banned", "admins", "public-docs"])
        self.assertEqual(table.rules[1].conditions, (Condition("role", "in", ("admin", "owner")),))

    def test_parse_defaults(self):
        self.assertEqual(parse_table({}), PolicyTable())
        self.assertEqual(parse_rule({"id": "r", "effect": "allow"}), Rule("r", ALLOW))
        self.assertEqual(parse_condition({"attribute": "a", "operator": "exists"}), Condition("a", "exists"))

    def test_parse_errors(self):
        cases = [
            (parse_table, []),
            (parse_table, {"rules": {}}),
            (parse_table, {"rules": [], "extra": 1}),
            (parse_table, {"default": "permit"}),
            (parse_table, {"rules": ["not a mapping"]}),
            (parse_rule, {"effect": "allow"}),
            (parse_rule, {"id": "r"}),
            (parse_rule, {"id": "r", "effect": "allow", "when": {}}),
            (parse_rule, {"id": "r", "effect": "allow", "priority": 1}),
            (parse_condition, "a == b"),
            (parse_condition, {"operator": "eq", "value": 1}),
            (parse_condition, {"attribute": "a"}),
            (parse_condition, {"attribute": "a", "operator": "eq", "value": 1, "note": "x"}),
            (parse_condition, {"attribute": "a", "operator": "eq"}),
        ]
        for parser, record in cases:
            with self.subTest(parser=parser.__name__, record=record):
                with self.assertRaises(PolicyEvalError):
                    parser(record)

    def test_unknown_keys_are_sorted_in_message(self):
        with self.assertRaisesRegex(PolicyEvalError, r"\['a', 'z'\]"):
            parse_table({"z": 1, "a": 2})


if __name__ == "__main__":
    unittest.main()
