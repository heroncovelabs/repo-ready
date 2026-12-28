import dataclasses
import unittest

from repo_ready.d28c_policy_eval_197 import (
    ALLOW,
    DENY,
    EQ,
    GE,
    GT,
    IN,
    LE,
    LT,
    NE,
    NOT_IN,
    Condition,
    Decision,
    Rule,
    TraceEntry,
    evaluate_policy,
)


def _rule(rule_id, effect, *conditions):
    return Rule(rule_id, effect, conditions)


class TestConditionOperators(unittest.TestCase):
    def check(self, condition, attributes):
        return condition.check(attributes)[0]

    def test_eq_and_ne_on_strings(self):
        self.assertTrue(self.check(Condition("role", EQ, "admin"), {"role": "admin"}))
        self.assertFalse(self.check(Condition("role", EQ, "admin"), {"role": "user"}))
        self.assertTrue(self.check(Condition("role", NE, "admin"), {"role": "user"}))
        self.assertFalse(self.check(Condition("role", NE, "admin"), {"role": "admin"}))

    def test_eq_does_not_mix_kinds(self):
        self.assertFalse(self.check(Condition("flag", EQ, 1), {"flag": True}))
        self.assertFalse(self.check(Condition("flag", EQ, True), {"flag": 1}))
        self.assertFalse(self.check(Condition("n", EQ, 1), {"n": "1"}))
        self.assertFalse(self.check(Condition("n", EQ, 0), {"n": None}))
        self.assertTrue(self.check(Condition("n", EQ, None), {"n": None}))
        self.assertTrue(self.check(Condition("n", NE, 1), {"n": True}))

    def test_eq_numbers_compare_by_value(self):
        self.assertTrue(self.check(Condition("n", EQ, 2), {"n": 2.0}))

    def test_in_and_not_in(self):
        self.assertTrue(self.check(Condition("env", IN, ["dev", "ci"]), {"env": "ci"}))
        self.assertFalse(self.check(Condition("env", IN, ("dev", "ci")), {"env": "prod"}))
        self.assertTrue(self.check(Condition("env", NOT_IN, frozenset({"prod"})), {"env": "dev"}))
        self.assertFalse(self.check(Condition("env", NOT_IN, ("prod",)), {"env": "prod"}))
        self.assertFalse(self.check(Condition("n", IN, (1,)), {"n": True}))

    def test_ordering_operators_on_numbers(self):
        attrs = {"size": 10}
        self.assertTrue(self.check(Condition("size", LT, 11), attrs))
        self.assertFalse(self.check(Condition("size", LT, 10), attrs))
        self.assertTrue(self.check(Condition("size", LE, 10), attrs))
        self.assertTrue(self.check(Condition("size", GT, 9.5), attrs))
        self.assertFalse(self.check(Condition("size", GT, 10), attrs))
        self.assertTrue(self.check(Condition("size", GE, 10), attrs))

    def test_ordering_operators_on_strings(self):
        self.assertTrue(self.check(Condition("v", GE, "1.0"), {"v": "1.2"}))
        self.assertFalse(self.check(Condition("v", LT, "a"), {"v": "b"}))

    def test_missing_attribute_does_not_hold_even_for_ne(self):
        holds, reason = Condition("role", NE, "admin").check({})
        self.assertFalse(holds)
        self.assertEqual(reason, "role is missing")

    def test_ordering_with_huge_int_and_float_does_not_overflow(self):
        huge = 10**400
        self.assertTrue(self.check(Condition("n", GT, 1.0), {"n": huge}))
        self.assertFalse(self.check(Condition("n", LT, -1.0), {"n": huge}))

    def test_reason_text_is_stable(self):
        holds, reason = Condition("size", GT, 10).check({"size": 3})
        self.assertFalse(holds)
        self.assertEqual(reason, "size gt 10 does not hold for 3")


class TestConditionValidation(unittest.TestCase):
    def test_unknown_operator_is_value_error(self):
        with self.assertRaises(ValueError):
            Condition("a", "matches", "x")

    def test_operator_must_be_str(self):
        with self.assertRaises(TypeError):
            Condition("a", None, "x")
        with self.assertRaises(TypeError):
            Condition("a", ["eq"], "x")

    def test_attribute_must_be_nonempty_str(self):
        with self.assertRaises(TypeError):
            Condition(1, EQ, "x")
        with self.assertRaises(ValueError):
            Condition("", EQ, "x")
        with self.assertRaises(ValueError):
            Condition("   ", EQ, "x")

    def test_value_must_be_scalar(self):
        with self.assertRaises(TypeError):
            Condition("a", EQ, ["x"])
        with self.assertRaises(TypeError):
            Condition("a", EQ, {"x": 1})
        with self.assertRaises(TypeError):
            Condition("a", EQ, b"x")

    def test_nonfinite_float_value_rejected(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    Condition("a", EQ, value)
                with self.assertRaises(ValueError):
                    Condition("a", GT, value)

    def test_set_operator_rejects_empty_and_string_values(self):
        with self.assertRaises(ValueError):
            Condition("a", IN, [])
        with self.assertRaises(TypeError):
            Condition("a", IN, "abc")
        with self.assertRaises(TypeError):
            Condition("a", NOT_IN, None)
        with self.assertRaises(TypeError):
            Condition("a", IN, {"x": 1})

    def test_set_operator_items_must_be_scalar_without_hashing(self):
        with self.assertRaises(TypeError):
            Condition("a", IN, [["nested"]])
        with self.assertRaises(TypeError):
            Condition("a", NOT_IN, [{"k": 1}])
        with self.assertRaises(ValueError):
            Condition("a", IN, [float("nan")])

    def test_ordering_rejects_bool_none_and_other_types(self):
        for value in (True, None, [1], ("a",)):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    Condition("a", LT, value)

    def test_set_value_is_stored_as_tuple(self):
        condition = Condition("a", IN, ["x", "y"])
        self.assertEqual(condition.value, ("x", "y"))


class TestRuleValidation(unittest.TestCase):
    def test_effect_must_be_allow_or_deny(self):
        with self.assertRaises(ValueError):
            Rule("r", "permit")
        with self.assertRaises(TypeError):
            Rule("r", None)

    def test_rule_id_must_be_nonempty_str(self):
        with self.assertRaises(TypeError):
            Rule(7, ALLOW)
        with self.assertRaises(ValueError):
            Rule("", ALLOW)

    def test_conditions_must_be_sequence_of_condition(self):
        with self.assertRaises(TypeError):
            Rule("r", ALLOW, "role")
        with self.assertRaises(TypeError):
            Rule("r", ALLOW, {"role": 1})
        with self.assertRaises(TypeError):
            Rule("r", ALLOW, [("role", EQ, "x")])
        with self.assertRaises(TypeError):
            Rule("r", ALLOW, None)

    def test_conditions_are_stored_as_tuple(self):
        rule = Rule("r", ALLOW, [Condition("a", EQ, 1)])
        self.assertIsInstance(rule.conditions, tuple)

    def test_description_must_be_str(self):
        with self.assertRaises(TypeError):
            Rule("r", ALLOW, (), 5)

    def test_empty_conditions_is_catch_all(self):
        decision = evaluate_policy([Rule("all", ALLOW)], {})
        self.assertEqual(decision.effect, ALLOW)
        self.assertEqual(decision.matched_rule_id, "all")

    def test_rules_are_frozen(self):
        rule = Rule("r", ALLOW)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.effect = DENY


class TestEvaluatePolicy(unittest.TestCase):
    def test_first_match_wins_and_later_rules_are_not_traced(self):
        rules = [
            _rule("allow-admin", ALLOW, Condition("role", EQ, "admin")),
            _rule("deny-big", DENY, Condition("size", GT, 10)),
        ]
        decision = evaluate_policy(rules, {"role": "admin", "size": 99})
        self.assertEqual(decision.effect, ALLOW)
        self.assertEqual(decision.matched_rule_id, "allow-admin")
        self.assertEqual(len(decision.trace), 1)
        self.assertFalse(decision.used_default)

    def test_trace_records_each_examined_rule_in_order(self):
        rules = [
            _rule("r1", DENY, Condition("role", EQ, "admin")),
            _rule("r2", DENY, Condition("size", GT, 10)),
            _rule("r3", ALLOW, Condition("env", IN, ["dev"])),
        ]
        decision = evaluate_policy(rules, {"role": "user", "size": 3, "env": "dev"})
        self.assertEqual(decision.matched_rule_id, "r3")
        self.assertEqual([entry.rule_id for entry in decision.trace], ["r1", "r2", "r3"])
        self.assertEqual([entry.matched for entry in decision.trace], [False, False, True])
        self.assertIsInstance(decision.trace[0], TraceEntry)
        self.assertEqual(decision.trace[0].effect, DENY)
        self.assertEqual(decision.trace[1].reason, "size gt 10 does not hold for 3")
        self.assertEqual(decision.trace[2].reason, "all conditions hold")

    def test_all_conditions_must_hold(self):
        rule = _rule("r", ALLOW, Condition("role", EQ, "admin"), Condition("size", LE, 5))
        decision = evaluate_policy([rule], {"role": "admin", "size": 6})
        self.assertEqual(decision.effect, DENY)
        self.assertIsNone(decision.matched_rule_id)
        self.assertTrue(decision.used_default)
        self.assertEqual(decision.trace[0].reason, "size le 5 does not hold for 6")

    def test_default_effect_when_no_rule_matches(self):
        rules = [_rule("r", ALLOW, Condition("role", EQ, "admin"))]
        self.assertEqual(evaluate_policy(rules, {"role": "x"}).effect, DENY)
        allow_default = evaluate_policy(rules, {"role": "x"}, default_effect=ALLOW)
        self.assertEqual(allow_default.effect, ALLOW)
        self.assertIsNone(allow_default.matched_rule_id)

    def test_deny_rule_can_match_before_allow(self):
        rules = [
            _rule("block", DENY, Condition("banned", EQ, True)),
            _rule("open", ALLOW),
        ]
        self.assertEqual(evaluate_policy(rules, {"banned": True}).effect, DENY)
        self.assertEqual(evaluate_policy(rules, {"banned": False}).effect, ALLOW)

    def test_empty_rule_table_uses_default(self):
        decision = evaluate_policy([], {"a": 1})
        self.assertEqual(decision, Decision(DENY, None, ()))
        self.assertEqual(evaluate_policy((), {}, default_effect=ALLOW).effect, ALLOW)

    def test_empty_attributes_only_match_catch_all_or_missing_checks(self):
        rules = [_rule("eq", ALLOW, Condition("a", EQ, 1)), _rule("catch", DENY)]
        decision = evaluate_policy(rules, {})
        self.assertEqual(decision.matched_rule_id, "catch")
        self.assertEqual(decision.trace[0].reason, "a is missing")

    def test_boundary_values(self):
        rules = [_rule("max", ALLOW, Condition("size", LE, 100))]
        self.assertEqual(evaluate_policy(rules, {"size": 100}).effect, ALLOW)
        self.assertEqual(evaluate_policy(rules, {"size": 101}).effect, DENY)
        self.assertEqual(evaluate_policy(rules, {"size": 0}).effect, ALLOW)

    def test_output_is_deterministic(self):
        rules = [
            _rule("a", DENY, Condition("x", GT, 1)),
            _rule("b", ALLOW, Condition("y", IN, ["p", "q"])),
        ]
        attrs = {"x": 0, "y": "q"}
        self.assertEqual(evaluate_policy(rules, attrs), evaluate_policy(rules, dict(attrs)))

    def test_decision_is_frozen(self):
        decision = evaluate_policy([], {})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            decision.effect = ALLOW


class TestEvaluatePolicyValidation(unittest.TestCase):
    def setUp(self):
        self.rules = [_rule("r", ALLOW, Condition("a", EQ, 1))]

    def test_rules_must_be_sequence(self):
        with self.assertRaises(TypeError):
            evaluate_policy(None, {})
        with self.assertRaises(TypeError):
            evaluate_policy("rules", {})
        with self.assertRaises(TypeError):
            evaluate_policy({"r": 1}, {})

    def test_rules_must_hold_rule_objects(self):
        with self.assertRaises(TypeError):
            evaluate_policy([("r", ALLOW)], {})
        with self.assertRaises(TypeError):
            evaluate_policy([None], {})

    def test_duplicate_rule_ids_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_policy([Rule("r", ALLOW), Rule("r", DENY)], {})

    def test_attributes_must_be_mapping(self):
        with self.assertRaises(TypeError):
            evaluate_policy(self.rules, None)
        with self.assertRaises(TypeError):
            evaluate_policy(self.rules, [("a", 1)])
        with self.assertRaises(TypeError):
            evaluate_policy(self.rules, "a=1")

    def test_attribute_names_must_be_nonempty_str(self):
        with self.assertRaises(TypeError):
            evaluate_policy(self.rules, {1: 1})
        with self.assertRaises(ValueError):
            evaluate_policy(self.rules, {"": 1})

    def test_attribute_values_must_be_scalar(self):
        for value in (["x"], {"k": 1}, (1,), object()):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    evaluate_policy(self.rules, {"a": value})

    def test_nonfinite_attribute_values_rejected(self):
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    evaluate_policy(self.rules, {"a": value})

    def test_invalid_record_rejected_even_when_irrelevant(self):
        with self.assertRaises(TypeError):
            evaluate_policy(self.rules, {"a": 1, "unused": [1, 2]})

    def test_default_effect_validation(self):
        with self.assertRaises(ValueError):
            evaluate_policy(self.rules, {}, default_effect="maybe")
        with self.assertRaises(TypeError):
            evaluate_policy(self.rules, {}, default_effect=None)
        with self.assertRaises(TypeError):
            evaluate_policy(self.rules, {}, default_effect=False)

    def test_huge_int_attributes_are_accepted(self):
        decision = evaluate_policy([_rule("r", ALLOW, Condition("n", EQ, 10**400))], {"n": 10**400})
        self.assertEqual(decision.effect, ALLOW)


class TestOrderingTypeErrors(unittest.TestCase):
    def test_ordering_against_wrong_attribute_type_raises(self):
        rules = [_rule("r", ALLOW, Condition("size", GT, 10))]
        with self.assertRaises(ValueError):
            evaluate_policy(rules, {"size": "big"})
        with self.assertRaises(ValueError):
            evaluate_policy(rules, {"size": True})
        with self.assertRaises(ValueError):
            evaluate_policy(rules, {"size": None})

    def test_ordering_string_against_number_raises(self):
        rules = [_rule("r", ALLOW, Condition("v", LT, "m"))]
        with self.assertRaises(ValueError):
            evaluate_policy(rules, {"v": 3})


if __name__ == "__main__":
    unittest.main()
