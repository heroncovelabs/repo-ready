import dataclasses
import unittest

from repo_ready.d28c_policy_eval_187 import (
    Condition,
    PolicyDecision,
    PolicyError,
    Rule,
    TraceStep,
    evaluate_policy,
    parse_rules,
)


def eq(attr, value):
    return Condition(attr, "eq", value)


class TestRuleConstruction(unittest.TestCase):
    def test_rule_fields_and_defaults(self):
        rule = Rule("r1", "allow")
        self.assertEqual(rule.when, ())
        self.assertEqual(rule.effect, "allow")

    def test_rejects_empty_or_blank_name(self):
        for bad in ["", "   ", None, 3]:
            with self.subTest(name=bad), self.assertRaises(PolicyError):
                Rule(bad, "allow")

    def test_rejects_unknown_effect(self):
        for bad in ["permit", "ALLOW", None, ["allow"]]:
            with self.subTest(effect=bad), self.assertRaises(PolicyError):
                Rule("r", bad)

    def test_when_must_be_tuple_of_conditions(self):
        with self.assertRaises(PolicyError):
            Rule("r", "allow", when=[eq("a", 1)])
        with self.assertRaises(PolicyError):
            Rule("r", "allow", when=(("a", "eq", 1),))

    def test_is_frozen(self):
        rule = Rule("r", "deny")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.effect = "allow"


class TestConditionValidation(unittest.TestCase):
    def test_unknown_operator(self):
        with self.assertRaises(PolicyError):
            Condition("a", "gt", 1)
        with self.assertRaises(PolicyError):
            Condition("a", None, 1)

    def test_attribute_must_be_nonempty_string(self):
        for bad in ["", " ", None, 1]:
            with self.subTest(attribute=bad), self.assertRaises(PolicyError):
                Condition(bad, "eq", 1)

    def test_valueless_operators_reject_value(self):
        Condition("a", "exists")
        Condition("a", "absent")
        with self.assertRaises(PolicyError):
            Condition("a", "exists", 1)
        with self.assertRaises(PolicyError):
            Condition("a", "absent", "")

    def test_eq_rejects_non_scalar_and_none(self):
        for bad in [None, [1], {"x": 1}, (1,), float("nan"), float("inf")]:
            with self.subTest(value=bad), self.assertRaises(PolicyError):
                Condition("a", "eq", bad)

    def test_eq_rejects_too_large_int_without_overflow(self):
        # Ints are accepted as-is; no float conversion may overflow.
        Condition("a", "eq", 10 ** 400)

    def test_set_operators_need_nonempty_tuple(self):
        Condition("a", "in", ("x", "y"))
        for bad in [["x"], "xy", (), None, {"x"}]:
            with self.subTest(value=bad), self.assertRaises(PolicyError):
                Condition("a", "in", bad)
            with self.subTest(value=bad), self.assertRaises(PolicyError):
                Condition("a", "not_in", bad)

    def test_set_elements_must_be_scalars(self):
        with self.assertRaises(PolicyError):
            Condition("a", "in", (["nested"],))
        with self.assertRaises(PolicyError):
            Condition("a", "in", (None,))
        with self.assertRaises(PolicyError):
            Condition("a", "not_in", ({"k": 1},))

    def test_describe(self):
        self.assertEqual(eq("env", "prod").describe(), "env eq 'prod'")
        self.assertEqual(Condition("env", "in", ("a", "b")).describe(), "env in ['a', 'b']")
        self.assertEqual(Condition("env", "exists").describe(), "env exists")


class TestEvaluateHappyPath(unittest.TestCase):
    def test_first_match_wins_and_later_rules_not_traced(self):
        rules = (
            Rule("deny-eu", "deny", (eq("region", "eu"),)),
            Rule("allow-all", "allow"),
        )
        decision = evaluate_policy(rules, {"region": "eu"})
        self.assertEqual(decision.effect, "deny")
        self.assertEqual(decision.rule, "deny-eu")
        self.assertFalse(decision.used_default)
        self.assertEqual(len(decision.trace), 1)

    def test_trace_explains_skipped_rules(self):
        rules = (
            Rule("a", "allow", (eq("team", "x"),)),
            Rule("b", "deny", (Condition("tier", "in", ("gold", "silver")),)),
            Rule("c", "allow", (eq("team", "ops"),)),
        )
        decision = evaluate_policy(rules, {"team": "ops", "tier": "bronze"})
        self.assertEqual(decision.rule, "c")
        self.assertEqual(decision.effect, "allow")
        self.assertEqual([s.index for s in decision.trace], [0, 1, 2])
        self.assertEqual([s.rule for s in decision.trace], ["a", "b", "c"])
        self.assertEqual([s.matched for s in decision.trace], [False, False, True])
        self.assertIn("'x'", decision.trace[0].reason)
        self.assertIn("fails", decision.trace[0].reason)
        self.assertIn("all 1 condition(s) hold", decision.trace[2].reason)

    def test_and_semantics_require_all_conditions(self):
        rules = (Rule("both", "allow", (eq("a", 1), eq("b", 2))),)
        self.assertEqual(evaluate_policy(rules, {"a": 1, "b": 2}).effect, "allow")
        d = evaluate_policy(rules, {"a": 1, "b": 3})
        self.assertTrue(d.used_default)
        self.assertEqual(d.trace[0].matched, False)

    def test_default_deny_when_nothing_matches(self):
        decision = evaluate_policy((Rule("r", "allow", (eq("a", 1),)),), {"a": 2})
        self.assertEqual(decision.effect, "deny")
        self.assertIsNone(decision.rule)
        self.assertTrue(decision.used_default)
        self.assertEqual(len(decision.trace), 1)

    def test_default_effect_allow(self):
        decision = evaluate_policy((), {}, default_effect="allow")
        self.assertEqual(decision.effect, "allow")
        self.assertTrue(decision.used_default)

    def test_catch_all_rule_matches_empty_attributes(self):
        decision = evaluate_policy((Rule("all", "allow"),), {})
        self.assertEqual(decision.rule, "all")
        self.assertEqual(decision.trace[0].reason, "no conditions; matches every resource")

    def test_empty_rules_and_attributes_use_default(self):
        decision = evaluate_policy([], {})
        self.assertEqual(decision.trace, ())
        self.assertEqual(decision.effect, "deny")

    def test_lists_are_accepted_as_rules(self):
        decision = evaluate_policy([Rule("r", "allow")], {})
        self.assertEqual(decision.rule, "r")

    def test_explain(self):
        allow = evaluate_policy((Rule("r", "allow"),), {})
        self.assertEqual(allow.explain(), "first match: rule 'r' -> allow")
        none = evaluate_policy((), {})
        self.assertEqual(none.explain(), "no rule matched; default deny")

    def test_result_types(self):
        decision = evaluate_policy((Rule("r", "allow"),), {})
        self.assertIsInstance(decision, PolicyDecision)
        self.assertIsInstance(decision.trace[0], TraceStep)
        self.assertIsInstance(decision.trace, tuple)


class TestOperators(unittest.TestCase):
    def check(self, cond, attrs, expected):
        decision = evaluate_policy((Rule("r", "allow", (cond,)),), attrs)
        self.assertEqual(not decision.used_default, expected, cond)

    def test_eq_text_bool_number(self):
        self.check(eq("s", "a"), {"s": "a"}, True)
        self.check(eq("s", "a"), {"s": "b"}, False)
        self.check(eq("f", True), {"f": True}, True)
        self.check(eq("f", True), {"f": 1}, False)
        self.check(eq("n", 1), {"n": 1.0}, True)
        self.check(eq("n", 1), {"n": True}, False)
        self.check(eq("n", 1), {"n": "1"}, False)

    def test_ne(self):
        self.check(Condition("s", "ne", "a"), {"s": "b"}, True)
        self.check(Condition("s", "ne", "a"), {"s": "a"}, False)
        self.check(Condition("n", "ne", 1), {"n": True}, True)

    def test_in_and_not_in(self):
        self.check(Condition("s", "in", ("a", "b")), {"s": "b"}, True)
        self.check(Condition("s", "in", ("a", "b")), {"s": "c"}, False)
        self.check(Condition("s", "not_in", ("a", "b")), {"s": "c"}, True)
        self.check(Condition("s", "not_in", ("a", "b")), {"s": "a"}, False)

    def test_exists_and_absent(self):
        self.check(Condition("s", "exists"), {"s": ""}, True)
        self.check(Condition("s", "exists"), {}, False)
        self.check(Condition("s", "absent"), {}, True)
        self.check(Condition("s", "absent"), {"s": 0}, False)

    def test_missing_attribute_fails_every_operator_but_absent(self):
        for cond in [eq("s", "a"), Condition("s", "ne", "a"),
                     Condition("s", "in", ("a",)), Condition("s", "not_in", ("a",)),
                     Condition("s", "exists")]:
            with self.subTest(op=cond.op):
                self.check(cond, {}, False)

    def test_numeric_boundaries_compare_exactly(self):
        big = 10 ** 400
        self.check(eq("n", big), {"n": big}, True)
        self.check(eq("n", big), {"n": big + 1}, False)
        self.check(Condition("n", "in", (0.0, -0.0)), {"n": 0}, True)
        self.check(eq("n", 1.5), {"n": 1.5}, True)


class TestAttributeValidation(unittest.TestCase):
    def rules(self):
        return (Rule("r", "allow"),)

    def test_attributes_must_be_mapping(self):
        for bad in [None, [("a", 1)], "a=1", 3]:
            with self.subTest(attributes=bad), self.assertRaises(PolicyError):
                evaluate_policy(self.rules(), bad)

    def test_attribute_keys_must_be_nonempty_strings(self):
        for bad_key in ["", " ", 1, None]:
            with self.subTest(key=bad_key), self.assertRaises(PolicyError):
                evaluate_policy(self.rules(), {bad_key: 1})

    def test_attribute_values_must_be_scalars(self):
        for bad in [None, [1], {"x": 1}, (1,), float("nan"), float("-inf"), b"x", object()]:
            with self.subTest(value=bad), self.assertRaises(PolicyError):
                evaluate_policy(self.rules(), {"a": bad})

    def test_large_int_attribute_is_accepted(self):
        decision = evaluate_policy((Rule("r", "allow", (Condition("n", "exists"),)),), {"n": 10 ** 400})
        self.assertEqual(decision.effect, "allow")


class TestRuleTableValidation(unittest.TestCase):
    def test_rules_must_be_list_or_tuple(self):
        for bad in [None, Rule("r", "allow"), "rules", {"r": Rule("r", "allow")}]:
            with self.subTest(rules=bad), self.assertRaises(PolicyError):
                evaluate_policy(bad, {})

    def test_rules_must_contain_only_rule_objects(self):
        with self.assertRaises(PolicyError):
            evaluate_policy([{"name": "r", "effect": "allow"}], {})
        with self.assertRaises(PolicyError):
            evaluate_policy([None], {})

    def test_duplicate_names_rejected(self):
        with self.assertRaises(PolicyError):
            evaluate_policy([Rule("r", "allow"), Rule("r", "deny")], {})

    def test_default_effect_validated(self):
        for bad in ["permit", None, True, ["deny"]]:
            with self.subTest(default=bad), self.assertRaises(PolicyError):
                evaluate_policy((), {}, default_effect=bad)

    def test_policy_error_is_value_error(self):
        self.assertTrue(issubclass(PolicyError, ValueError))


class TestParseRules(unittest.TestCase):
    def test_parses_in_order(self):
        rules = parse_rules([
            {"name": "a", "effect": "deny",
             "when": [{"attribute": "env", "op": "eq", "value": "prod"}]},
            {"name": "b", "effect": "allow"},
        ])
        self.assertEqual([r.name for r in rules], ["a", "b"])
        self.assertEqual(rules[0].when, (Condition("env", "eq", "prod"),))
        self.assertEqual(rules[1].when, ())

    def test_when_none_means_no_conditions(self):
        rules = parse_rules([{"name": "a", "effect": "allow", "when": None}])
        self.assertEqual(rules[0].when, ())

    def test_list_values_become_tuples(self):
        rules = parse_rules([{"name": "a", "effect": "allow", "when": [
            {"attribute": "tier", "op": "in", "value": ["gold", "silver"]}]}])
        self.assertEqual(rules[0].when[0].value, ("gold", "silver"))

    def test_valueless_ops_need_no_value(self):
        rules = parse_rules([{"name": "a", "effect": "allow", "when": [
            {"attribute": "owner", "op": "exists"}]}])
        self.assertIsNone(rules[0].when[0].value)

    def test_records_must_be_list_or_tuple_of_mappings(self):
        for bad in [None, {"name": "a", "effect": "allow"}, "rules"]:
            with self.subTest(records=bad), self.assertRaises(PolicyError):
                parse_rules(bad)
        with self.assertRaises(PolicyError):
            parse_rules(["not a mapping"])

    def test_missing_required_keys(self):
        with self.assertRaises(PolicyError):
            parse_rules([{"effect": "allow"}])
        with self.assertRaises(PolicyError):
            parse_rules([{"name": "a"}])

    def test_unknown_keys_rejected(self):
        with self.assertRaises(PolicyError):
            parse_rules([{"name": "a", "effect": "allow", "efect": "deny"}])
        with self.assertRaises(PolicyError):
            parse_rules([{"name": "a", "effect": "allow", "when": [
                {"attribute": "x", "op": "exists", "vaule": 1}]}])

    def test_non_string_keys_rejected(self):
        with self.assertRaises(PolicyError):
            parse_rules([{1: "x", "name": "a", "effect": "allow"}])

    def test_invalid_effect_and_name(self):
        with self.assertRaises(PolicyError):
            parse_rules([{"name": "a", "effect": "maybe"}])
        with self.assertRaises(PolicyError):
            parse_rules([{"name": "", "effect": "allow"}])
        with self.assertRaises(PolicyError):
            parse_rules([{"name": ["a"], "effect": "allow"}])

    def test_when_must_be_list_of_mappings(self):
        with self.assertRaises(PolicyError):
            parse_rules([{"name": "a", "effect": "allow", "when": {"attribute": "x"}}])
        with self.assertRaises(PolicyError):
            parse_rules([{"name": "a", "effect": "allow", "when": ["x"]}])

    def test_condition_record_validation(self):
        bad_conditions = [
            {"attribute": "x", "op": "gt", "value": 1},
            {"attribute": "x", "op": None, "value": 1},
            {"op": "eq", "value": 1},
            {"attribute": "x", "value": 1},
            {"attribute": "", "op": "eq", "value": 1},
            {"attribute": "x", "op": "eq"},
            {"attribute": "x", "op": "in", "value": "abc"},
            {"attribute": "x", "op": "in", "value": []},
            {"attribute": "x", "op": "in", "value": [["nested"]]},
            {"attribute": "x", "op": "eq", "value": [1]},
            {"attribute": "x", "op": "exists", "value": 1},
        ]
        for cond in bad_conditions:
            with self.subTest(condition=cond), self.assertRaises(PolicyError):
                parse_rules([{"name": "a", "effect": "allow", "when": [cond]}])

    def test_duplicate_names_rejected(self):
        with self.assertRaises(PolicyError):
            parse_rules([{"name": "a", "effect": "allow"}, {"name": "a", "effect": "deny"}])

    def test_parsed_rules_evaluate(self):
        rules = parse_rules([
            {"name": "block-ext", "effect": "deny",
             "when": [{"attribute": "ext", "op": "in", "value": [".exe", ".bat"]}]},
            {"name": "allow-docs", "effect": "allow",
             "when": [{"attribute": "kind", "op": "eq", "value": "doc"}]},
        ])
        self.assertEqual(evaluate_policy(rules, {"ext": ".exe", "kind": "doc"}).rule, "block-ext")
        self.assertEqual(evaluate_policy(rules, {"ext": ".md", "kind": "doc"}).rule, "allow-docs")
        self.assertEqual(evaluate_policy(rules, {"ext": ".md", "kind": "img"}).effect, "deny")


class TestDeterminism(unittest.TestCase):
    def test_repeated_evaluation_is_identical(self):
        rules = (
            Rule("a", "allow", (eq("x", 1),)),
            Rule("b", "deny", (Condition("y", "exists"),)),
        )
        attrs = {"x": 2, "y": "z"}
        first = evaluate_policy(rules, attrs)
        for _ in range(3):
            self.assertEqual(evaluate_policy(rules, attrs), first)

    def test_attribute_order_does_not_change_result(self):
        rules = (Rule("a", "allow", (eq("x", 1), eq("y", 2))),)
        self.assertEqual(evaluate_policy(rules, {"x": 1, "y": 2}),
                         evaluate_policy(rules, {"y": 2, "x": 1}))

    def test_inputs_not_mutated(self):
        attrs = {"x": 1}
        rules = [Rule("a", "allow", (eq("x", 1),))]
        evaluate_policy(rules, attrs)
        self.assertEqual(attrs, {"x": 1})
        self.assertEqual(len(rules), 1)


if __name__ == "__main__":
    unittest.main()
