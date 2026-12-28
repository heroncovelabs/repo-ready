import math
import unittest

from repo_ready.d28c_policy_eval_117 import (
    EFFECTS,
    OPERATORS,
    Condition,
    PolicyDecision,
    PolicyEvalError,
    Rule,
    TraceEntry,
    evaluate_policy,
)


def allow(name, *conditions):
    return Rule(name, "allow", tuple(conditions))


def deny(name, *conditions):
    return Rule(name, "deny", tuple(conditions))


class TestConstants(unittest.TestCase):
    def test_effects_and_operators(self) -> None:
        self.assertEqual(EFFECTS, frozenset({"allow", "deny"}))
        self.assertEqual(
            OPERATORS, frozenset({"eq", "ne", "in", "not_in", "lt", "le", "gt", "ge"})
        )


class TestConditionValidation(unittest.TestCase):
    def test_valid_scalar_condition(self) -> None:
        cond = Condition("env", "eq", "prod")
        self.assertEqual(cond.value, "prod")

    def test_membership_is_sorted_tuple(self) -> None:
        cond = Condition("tier", "in", {3, 1, 2})
        self.assertEqual(cond.value, (1, 2, 3))
        cond2 = Condition("tier", "in", [3, 1, 2])
        self.assertEqual(cond2.value, (1, 2, 3))

    def test_rejects_empty_attribute(self) -> None:
        for name in ("", "   "):
            with self.subTest(name=name):
                with self.assertRaises(PolicyEvalError):
                    Condition(name, "eq", 1)

    def test_rejects_non_string_attribute(self) -> None:
        for name in (None, 1, ["env"], ("env",)):
            with self.subTest(name=name):
                with self.assertRaises(PolicyEvalError):
                    Condition(name, "eq", 1)

    def test_rejects_unknown_operator(self) -> None:
        for op in ("EQ", "=", "contains", None, ["eq"]):
            with self.subTest(op=op):
                with self.assertRaises(PolicyEvalError):
                    Condition("env", op, "prod")

    def test_rejects_unsupported_value_types(self) -> None:
        for value in (None, [1], {"a": 1}, b"x", object()):
            with self.subTest(value=value):
                with self.assertRaises(PolicyEvalError):
                    Condition("env", "eq", value)

    def test_rejects_non_finite_float(self) -> None:
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(PolicyEvalError):
                    Condition("score", "lt", value)

    def test_huge_int_is_accepted_without_overflow(self) -> None:
        cond = Condition("size", "lt", 10**400)
        self.assertEqual(cond.value, 10**400)

    def test_rejects_bool_for_ordering(self) -> None:
        for op in ("lt", "le", "gt", "ge"):
            with self.subTest(op=op):
                with self.assertRaises(PolicyEvalError):
                    Condition("flag", op, True)

    def test_bool_allowed_for_equality(self) -> None:
        self.assertEqual(Condition("flag", "eq", True).value, True)

    def test_membership_requires_collection(self) -> None:
        for value in ("abc", 5, None):
            with self.subTest(value=value):
                with self.assertRaises(PolicyEvalError):
                    Condition("env", "in", value)

    def test_membership_rejects_empty(self) -> None:
        for value in ([], (), set()):
            with self.subTest(value=value):
                with self.assertRaises(PolicyEvalError):
                    Condition("env", "not_in", value)

    def test_membership_rejects_mixed_types(self) -> None:
        with self.assertRaises(PolicyEvalError):
            Condition("env", "in", ["a", 1])

    def test_membership_rejects_unhashable_items_cleanly(self) -> None:
        with self.assertRaises(PolicyEvalError):
            Condition("env", "in", [["nested"]])

    def test_membership_rejects_non_finite_items(self) -> None:
        with self.assertRaises(PolicyEvalError):
            Condition("score", "in", [1.0, math.nan])

    def test_describe(self) -> None:
        self.assertEqual(Condition("priority", "gt", 3).describe(), "priority > 3")
        self.assertEqual(
            Condition("env", "not_in", ["b", "a"]).describe(),
            "env not in ['a', 'b']",
        )


class TestRuleValidation(unittest.TestCase):
    def test_valid_rule_normalizes_conditions_to_tuple(self) -> None:
        rule = Rule("r", "allow", [Condition("env", "eq", "prod")])
        self.assertIsInstance(rule.conditions, tuple)

    def test_rejects_bad_name(self) -> None:
        for name in ("", "  ", None, 3):
            with self.subTest(name=name):
                with self.assertRaises(PolicyEvalError):
                    Rule(name, "allow")

    def test_rejects_bad_effect(self) -> None:
        for effect in ("ALLOW", "permit", None, ["allow"]):
            with self.subTest(effect=effect):
                with self.assertRaises(PolicyEvalError):
                    Rule("r", effect)

    def test_rejects_bad_conditions_container(self) -> None:
        for conds in ("eq", None, {"a": 1}):
            with self.subTest(conds=conds):
                with self.assertRaises(PolicyEvalError):
                    Rule("r", "allow", conds)

    def test_rejects_non_condition_items(self) -> None:
        with self.assertRaises(PolicyEvalError):
            Rule("r", "allow", (("env", "eq", "prod"),))

    def test_empty_conditions_is_catch_all(self) -> None:
        decision = evaluate_policy([allow("all")], {})
        self.assertEqual(decision.effect, "allow")
        self.assertEqual(decision.matched_rule, "all")


class TestEvaluateHappyPath(unittest.TestCase):
    def test_first_match_wins(self) -> None:
        rules = [
            deny("block-dev", Condition("env", "eq", "dev")),
            allow("allow-all", Condition("env", "in", ["dev", "prod"])),
        ]
        decision = evaluate_policy(rules, {"env": "dev"})
        self.assertEqual(decision.effect, "deny")
        self.assertEqual(decision.matched_rule, "block-dev")
        self.assertFalse(decision.used_default)

    def test_later_rule_matches_when_earlier_fails(self) -> None:
        rules = [
            deny("block-dev", Condition("env", "eq", "dev")),
            allow("allow-prod", Condition("env", "eq", "prod")),
        ]
        decision = evaluate_policy(rules, {"env": "prod"})
        self.assertEqual(decision.effect, "allow")
        self.assertEqual(decision.matched_rule, "allow-prod")

    def test_trace_lists_rules_in_table_order_ending_with_match(self) -> None:
        rules = [
            deny("r1", Condition("env", "eq", "dev")),
            deny("r2", Condition("level", "gt", 5)),
            allow("r3", Condition("env", "eq", "prod")),
            deny("r4", Condition("env", "eq", "prod")),
        ]
        decision = evaluate_policy(rules, {"env": "prod", "level": 1})
        self.assertEqual(decision.matched_rule, "r3")
        self.assertEqual([t.rule_name for t in decision.trace], ["r1", "r2", "r3"])
        self.assertEqual(
            [t.matched for t in decision.trace], [False, False, True]
        )
        self.assertEqual(decision.trace[2], TraceEntry("r3", True, ()))

    def test_trace_failure_messages_explain_each_failed_condition(self) -> None:
        rules = [
            allow(
                "strict",
                Condition("env", "eq", "prod"),
                Condition("level", "ge", 5),
            ),
        ]
        decision = evaluate_policy(rules, {"env": "dev", "level": 1})
        entry = decision.trace[0]
        self.assertFalse(entry.matched)
        self.assertEqual(len(entry.failures), 2)
        self.assertIn("env == 'prod' failed", entry.failures[0])
        self.assertIn("level >= 5 failed", entry.failures[1])

    def test_default_effect_when_nothing_matches(self) -> None:
        rules = [allow("prod-only", Condition("env", "eq", "prod"))]
        decision = evaluate_policy(rules, {"env": "dev"})
        self.assertEqual(decision.effect, "deny")
        self.assertIsNone(decision.matched_rule)
        self.assertTrue(decision.used_default)
        self.assertEqual(len(decision.trace), 1)
        self.assertFalse(decision.trace[0].matched)

    def test_custom_default_effect(self) -> None:
        decision = evaluate_policy([], {}, default_effect="allow")
        self.assertEqual(decision.effect, "allow")
        self.assertTrue(decision.used_default)

    def test_result_type(self) -> None:
        decision = evaluate_policy([], {})
        self.assertIsInstance(decision, PolicyDecision)
        self.assertEqual(decision.trace, ())

    def test_deterministic_repeated_evaluation(self) -> None:
        rules = [
            deny("a", Condition("tier", "in", {2, 1})),
            allow("b", Condition("tier", "not_in", [1])),
        ]
        first = evaluate_policy(rules, {"tier": 2})
        second = evaluate_policy(rules, {"tier": 2})
        self.assertEqual(first, second)


class TestOperators(unittest.TestCase):
    def test_eq_and_ne(self) -> None:
        self.assertEqual(
            evaluate_policy([allow("r", Condition("a", "eq", "x"))], {"a": "x"}).effect,
            "allow",
        )
        self.assertEqual(
            evaluate_policy([allow("r", Condition("a", "ne", "x"))], {"a": "x"}).effect,
            "deny",
        )
        self.assertEqual(
            evaluate_policy([allow("r", Condition("a", "ne", "x"))], {"a": "y"}).effect,
            "allow",
        )

    def test_in_and_not_in(self) -> None:
        self.assertTrue(
            evaluate_policy([allow("r", Condition("a", "in", ["x", "y"]))], {"a": "y"}).matched_rule
        )
        self.assertEqual(
            evaluate_policy([allow("r", Condition("a", "not_in", ["x", "y"]))], {"a": "y"}).used_default,
            True,
        )

    def test_ordering_operators_on_numbers(self) -> None:
        resource = {"n": 5}
        cases = [
            ("lt", 6, True), ("lt", 5, False),
            ("le", 5, True), ("le", 4, False),
            ("gt", 4, True), ("gt", 5, False),
            ("ge", 5, True), ("ge", 6, False),
        ]
        for op, bound, expect in cases:
            with self.subTest(op=op, bound=bound):
                decision = evaluate_policy([allow("r", Condition("n", op, bound))], resource)
                self.assertEqual(decision.matched_rule is not None, expect)

    def test_ordering_on_strings(self) -> None:
        decision = evaluate_policy([allow("r", Condition("v", "ge", "b"))], {"v": "c"})
        self.assertEqual(decision.matched_rule, "r")

    def test_int_float_compare_as_numbers(self) -> None:
        decision = evaluate_policy([allow("r", Condition("n", "eq", 2.0))], {"n": 2})
        self.assertEqual(decision.matched_rule, "r")

    def test_boundary_values(self) -> None:
        big = 10**400
        self.assertEqual(
            evaluate_policy([allow("r", Condition("n", "lt", big))], {"n": big - 1}).matched_rule,
            "r",
        )
        self.assertEqual(
            evaluate_policy([allow("r", Condition("n", "gt", -1.5))], {"n": -1.0}).matched_rule,
            "r",
        )

    def test_bool_equality(self) -> None:
        self.assertEqual(
            evaluate_policy([allow("r", Condition("f", "eq", True))], {"f": True}).matched_rule,
            "r",
        )
        self.assertIsNone(
            evaluate_policy([allow("r", Condition("f", "eq", True))], {"f": False}).matched_rule,
        )


class TestEvaluateEdgeCases(unittest.TestCase):
    def test_missing_attribute_fails_condition_without_error(self) -> None:
        decision = evaluate_policy([allow("r", Condition("env", "eq", "prod"))], {})
        self.assertTrue(decision.used_default)
        self.assertEqual(decision.trace[0].failures, ("env: attribute missing",))

    def test_empty_rules_and_resource(self) -> None:
        decision = evaluate_policy((), {})
        self.assertEqual(decision.effect, "deny")
        self.assertEqual(decision.trace, ())

    def test_tuple_rules_accepted(self) -> None:
        decision = evaluate_policy((allow("r"),), {})
        self.assertEqual(decision.matched_rule, "r")

    def test_extra_resource_attributes_ignored(self) -> None:
        decision = evaluate_policy([allow("r", Condition("a", "eq", 1))], {"a": 1, "zz": "x"})
        self.assertEqual(decision.matched_rule, "r")

    def test_all_conditions_evaluated_for_trace(self) -> None:
        rules = [
            allow("r", Condition("a", "eq", 1), Condition("b", "eq", 2), Condition("c", "eq", 3)),
        ]
        decision = evaluate_policy(rules, {"a": 0, "b": 0, "c": 3})
        self.assertEqual(len(decision.trace[0].failures), 2)

    def test_trace_stops_at_first_match(self) -> None:
        rules = [
            allow("first"),
            deny("second", Condition("env", "eq", "prod")),
        ]
        decision = evaluate_policy(rules, {"env": "prod"})
        self.assertEqual(decision.matched_rule, "first")
        self.assertEqual([t.rule_name for t in decision.trace], ["first"])


class TestEvaluateErrors(unittest.TestCase):
    def test_rules_must_be_sequence(self) -> None:
        for rules in ("abc", None, {"r": 1}, 3):
            with self.subTest(rules=rules):
                with self.assertRaises(PolicyEvalError):
                    evaluate_policy(rules, {})

    def test_rules_must_hold_rule_objects(self) -> None:
        with self.assertRaises(PolicyEvalError):
            evaluate_policy([("allow", "r")], {})

    def test_duplicate_rule_names_rejected(self) -> None:
        with self.assertRaises(PolicyEvalError):
            evaluate_policy([allow("r"), deny("r")], {})

    def test_bad_default_effect(self) -> None:
        for effect in ("ALLOW", None, ["deny"], True):
            with self.subTest(effect=effect):
                with self.assertRaises(PolicyEvalError):
                    evaluate_policy([], {}, default_effect=effect)

    def test_resource_must_be_mapping(self) -> None:
        for resource in (None, [("env", "prod")], "env", 1):
            with self.subTest(resource=resource):
                with self.assertRaises(PolicyEvalError):
                    evaluate_policy([], resource)

    def test_resource_keys_must_be_non_empty_strings(self) -> None:
        for key in ("", "  ", 1, None, ("a",)):
            with self.subTest(key=key):
                with self.assertRaises(PolicyEvalError):
                    evaluate_policy([], {key: "x"})

    def test_resource_values_must_be_supported_scalars(self) -> None:
        for value in (None, [1], {"a": 1}, b"x", object()):
            with self.subTest(value=value):
                with self.assertRaises(PolicyEvalError):
                    evaluate_policy([], {"a": value})

    def test_resource_non_finite_float_rejected(self) -> None:
        for value in (math.nan, math.inf):
            with self.subTest(value=value):
                with self.assertRaises(PolicyEvalError):
                    evaluate_policy([], {"a": value})

    def test_type_mismatch_is_malformed_record(self) -> None:
        with self.assertRaises(PolicyEvalError):
            evaluate_policy([allow("r", Condition("n", "gt", 1))], {"n": "5"})

    def test_bool_resource_vs_int_condition_rejected(self) -> None:
        with self.assertRaises(PolicyEvalError):
            evaluate_policy([allow("r", Condition("n", "eq", 1))], {"n": True})

    def test_membership_type_mismatch_rejected(self) -> None:
        with self.assertRaises(PolicyEvalError):
            evaluate_policy([allow("r", Condition("n", "in", [1, 2]))], {"n": "1"})

    def test_mismatch_in_later_rule_still_raises(self) -> None:
        rules = [
            allow("first", Condition("env", "eq", "prod")),
            deny("second", Condition("env", "eq", 1)),
        ]
        with self.assertRaises(PolicyEvalError):
            evaluate_policy(rules, {"env": "prod"})

    def test_malformed_value_type_not_compared(self) -> None:
        with self.assertRaises(PolicyEvalError):
            evaluate_policy([allow("r", Condition("n", "eq", 1))], {"n": [1]})


class TestErrorType(unittest.TestCase):
    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PolicyEvalError, ValueError))


if __name__ == "__main__":
    unittest.main()
