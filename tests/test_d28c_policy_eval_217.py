import unittest

from repo_ready.d28c_policy_eval_217 import (
    ALLOW,
    DENY,
    OPERATORS,
    Condition,
    PolicyDecision,
    PolicyEvalError,
    Rule,
    evaluate_policy,
    explain_decision,
)


def cond(attribute, operator, value=None):
    return Condition(attribute, operator, value)


class TestConditionValidation(unittest.TestCase):
    def test_operator_set_is_fixed(self):
        self.assertEqual(
            OPERATORS,
            ("eq", "ne", "lt", "le", "gt", "ge", "in", "not_in", "present", "absent"),
        )

    def test_rejects_unknown_operator(self):
        with self.assertRaises(PolicyEvalError):
            cond("team", "matches", "x")

    def test_rejects_non_string_operator(self):
        with self.assertRaises(PolicyEvalError):
            Condition("team", None, "x")

    def test_rejects_empty_or_non_string_attribute(self):
        for attribute in ("", "   ", None, 3, ["team"]):
            with self.subTest(attribute=attribute):
                with self.assertRaises(PolicyEvalError):
                    cond(attribute, "eq", "x")

    def test_existence_operators_reject_value(self):
        cond("team", "present")
        cond("team", "absent")
        with self.assertRaises(PolicyEvalError):
            cond("team", "present", "x")
        with self.assertRaises(PolicyEvalError):
            cond("team", "absent", 0)

    def test_rejects_non_scalar_values(self):
        for value in ([["a"]], {"a": 1}, object(), b"raw", set()):
            with self.subTest(value=value):
                with self.assertRaises(PolicyEvalError):
                    cond("team", "eq", value)

    def test_rejects_non_finite_float(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(PolicyEvalError):
                    cond("score", "lt", value)

    def test_accepts_huge_int_without_overflow(self):
        huge = 10**400
        c = cond("size", "lt", huge)
        self.assertEqual(c.value, huge)

    def test_membership_requires_non_empty_list_or_tuple(self):
        for value in ("abc", None, {"a"}, 3, []):
            with self.subTest(value=value):
                with self.assertRaises(PolicyEvalError):
                    cond("team", "in", value)

    def test_membership_normalizes_list_to_tuple(self):
        self.assertEqual(cond("team", "in", ["a", "b"]).value, ("a", "b"))

    def test_membership_rejects_mixed_kinds(self):
        with self.assertRaises(PolicyEvalError):
            cond("x", "in", [1, "a"])
        with self.assertRaises(PolicyEvalError):
            cond("x", "not_in", [True, 1])

    def test_membership_rejects_nested_element(self):
        with self.assertRaises(PolicyEvalError):
            cond("x", "in", [["a"], ["b"]])

    def test_ordering_rejects_bool_and_other_types(self):
        for value in (True, None, [1], b"x"):
            with self.subTest(value=value):
                with self.assertRaises(PolicyEvalError):
                    cond("n", "lt", value)

    def test_ordering_accepts_number_and_string(self):
        cond("n", "ge", 3)
        cond("n", "le", 2.5)
        cond("s", "gt", "m")

    def test_equality_accepts_bool(self):
        self.assertIs(cond("flag", "eq", True).value, True)


class TestRuleValidation(unittest.TestCase):
    def test_rejects_bad_name(self):
        for name in ("", " ", None, 1):
            with self.subTest(name=name):
                with self.assertRaises(PolicyEvalError):
                    Rule(name, ALLOW)

    def test_rejects_bad_effect(self):
        for effect in ("permit", "", None, True, ["allow"]):
            with self.subTest(effect=effect):
                with self.assertRaises(PolicyEvalError):
                    Rule("r", effect)

    def test_rejects_non_sequence_conditions(self):
        for conditions in ("team", None, {"a": 1}, cond("t", "present")):
            with self.subTest(conditions=conditions):
                with self.assertRaises(PolicyEvalError):
                    Rule("r", ALLOW, conditions)

    def test_rejects_non_condition_items(self):
        with self.assertRaises(PolicyEvalError):
            Rule("r", ALLOW, [("team", "eq", "a")])

    def test_normalizes_conditions_to_tuple(self):
        rule = Rule("r", ALLOW, [cond("team", "present")])
        self.assertEqual(rule.conditions, (cond("team", "present"),))


class TestEvaluatePolicyHappyPath(unittest.TestCase):
    def setUp(self):
        self.rules = [
            Rule("deny-archived", DENY, (cond("archived", "eq", True),)),
            Rule(
                "allow-core",
                ALLOW,
                (cond("team", "in", ["core", "infra"]), cond("level", "ge", 2)),
            ),
            Rule("allow-public", ALLOW, (cond("visibility", "eq", "public"),)),
        ]

    def test_first_match_wins(self):
        decision = evaluate_policy(
            self.rules, {"archived": False, "team": "core", "level": 3, "visibility": "public"}
        )
        self.assertEqual(decision.effect, ALLOW)
        self.assertEqual(decision.matched_rule, "allow-core")
        self.assertFalse(decision.default_applied)

    def test_earlier_deny_overrides_later_allow(self):
        decision = evaluate_policy(
            self.rules, {"archived": True, "visibility": "public"}
        )
        self.assertEqual(decision.effect, DENY)
        self.assertEqual(decision.matched_rule, "deny-archived")

    def test_trace_stops_at_first_match_in_table_order(self):
        decision = evaluate_policy(self.rules, {"team": "core", "level": 2})
        self.assertEqual([s.rule_name for s in decision.trace], ["deny-archived", "allow-core"])
        self.assertEqual([s.index for s in decision.trace], [0, 1])
        self.assertEqual([s.matched for s in decision.trace], [False, True])

    def test_trace_records_each_condition_outcome(self):
        decision = evaluate_policy(self.rules, {"team": "core", "level": 1})
        step = decision.trace[1]
        self.assertFalse(step.matched)
        self.assertEqual(
            [(c.attribute, c.operator, c.matched) for c in step.conditions],
            [("team", "in", True), ("level", "ge", False)],
        )

    def test_default_deny_when_nothing_matches(self):
        decision = evaluate_policy(self.rules, {"team": "sales"})
        self.assertEqual(decision.effect, DENY)
        self.assertIsNone(decision.matched_rule)
        self.assertTrue(decision.default_applied)
        self.assertEqual(len(decision.trace), 3)

    def test_custom_default_effect(self):
        decision = evaluate_policy([], {}, default_effect=ALLOW)
        self.assertEqual(decision.effect, ALLOW)
        self.assertTrue(decision.default_applied)

    def test_returns_policy_decision(self):
        self.assertIsInstance(evaluate_policy(self.rules, {}), PolicyDecision)

    def test_is_deterministic(self):
        attrs = {"team": "core", "level": 5}
        self.assertEqual(evaluate_policy(self.rules, attrs), evaluate_policy(self.rules, attrs))

    def test_rule_without_conditions_matches_everything(self):
        decision = evaluate_policy([Rule("all", ALLOW)], {})
        self.assertEqual(decision.effect, ALLOW)
        self.assertEqual(decision.trace[0].conditions, ())

    def test_empty_rule_table_uses_default(self):
        decision = evaluate_policy((), {"a": 1})
        self.assertEqual(decision.effect, DENY)
        self.assertEqual(decision.trace, ())

    def test_tuple_rules_accepted(self):
        decision = evaluate_policy(tuple(self.rules), {"visibility": "public"})
        self.assertEqual(decision.matched_rule, "allow-public")


class TestOperators(unittest.TestCase):
    def check(self, condition, attrs, expected):
        decision = evaluate_policy([Rule("r", ALLOW, (condition,))], attrs, DENY)
        self.assertEqual(decision.effect == ALLOW, expected, msg=f"{condition} {attrs}")

    def test_eq_and_ne_string(self):
        self.check(cond("a", "eq", "x"), {"a": "x"}, True)
        self.check(cond("a", "eq", "x"), {"a": "y"}, False)
        self.check(cond("a", "ne", "x"), {"a": "y"}, True)

    def test_eq_mismatched_kinds_is_unequal_not_error(self):
        self.check(cond("a", "eq", 1), {"a": "1"}, False)
        self.check(cond("a", "ne", 1), {"a": "1"}, True)
        self.check(cond("a", "eq", 1), {"a": True}, False)
        self.check(cond("a", "eq", True), {"a": 1}, False)
        self.check(cond("a", "eq", 0), {"a": False}, False)

    def test_eq_int_and_float_compare_numerically(self):
        self.check(cond("a", "eq", 2), {"a": 2.0}, True)

    def test_ordering_numbers(self):
        self.check(cond("n", "lt", 5), {"n": 4}, True)
        self.check(cond("n", "lt", 5), {"n": 5}, False)
        self.check(cond("n", "le", 5), {"n": 5}, True)
        self.check(cond("n", "gt", 5.5), {"n": 6}, True)
        self.check(cond("n", "ge", 5), {"n": 4.99}, False)

    def test_ordering_strings(self):
        self.check(cond("s", "lt", "b"), {"s": "a"}, True)
        self.check(cond("s", "ge", "b"), {"s": "a"}, False)

    def test_ordering_kind_mismatch_raises(self):
        with self.assertRaises(PolicyEvalError):
            evaluate_policy([Rule("r", ALLOW, (cond("n", "lt", 5),))], {"n": "4"})
        with self.assertRaises(PolicyEvalError):
            evaluate_policy([Rule("r", ALLOW, (cond("n", "lt", 5),))], {"n": True})

    def test_ordering_on_missing_attribute_does_not_match(self):
        self.check(cond("n", "lt", 5), {}, False)

    def test_membership(self):
        self.check(cond("t", "in", ["a", "b"]), {"t": "b"}, True)
        self.check(cond("t", "in", ["a", "b"]), {"t": "c"}, False)
        self.check(cond("t", "not_in", ["a", "b"]), {"t": "c"}, True)
        self.check(cond("t", "not_in", ["a", "b"]), {"t": "a"}, False)

    def test_membership_mismatch_kind_is_not_found(self):
        self.check(cond("t", "in", [1, 2]), {"t": "1"}, False)
        self.check(cond("t", "not_in", [1, 2]), {"t": "1"}, True)

    def test_presence(self):
        self.check(cond("t", "present"), {"t": ""}, True)
        self.check(cond("t", "present"), {}, False)
        self.check(cond("t", "absent"), {}, True)
        self.check(cond("t", "absent"), {"t": 0}, False)

    def test_missing_attribute_fails_value_operators(self):
        for op, value in (("eq", 1), ("ne", 1), ("in", [1]), ("not_in", [1])):
            with self.subTest(op=op):
                self.check(cond("t", op, value), {}, False)

    def test_all_conditions_must_match(self):
        rule = Rule("r", ALLOW, (cond("a", "eq", 1), cond("b", "eq", 2)))
        self.assertEqual(evaluate_policy([rule], {"a": 1, "b": 2}).effect, ALLOW)
        self.assertEqual(evaluate_policy([rule], {"a": 1, "b": 3}).effect, DENY)


class TestEvaluatePolicyErrors(unittest.TestCase):
    def test_rejects_invalid_default_effect(self):
        for default in ("permit", None, True, ["deny"]):
            with self.subTest(default=default):
                with self.assertRaises(PolicyEvalError):
                    evaluate_policy([], {}, default_effect=default)

    def test_rejects_non_sequence_rules(self):
        for rules in ("abc", None, {"r": 1}, Rule("r", ALLOW)):
            with self.subTest(rules=rules):
                with self.assertRaises(PolicyEvalError):
                    evaluate_policy(rules, {})

    def test_rejects_non_rule_items(self):
        with self.assertRaises(PolicyEvalError):
            evaluate_policy([("r", ALLOW)], {})
        with self.assertRaises(PolicyEvalError):
            evaluate_policy([None], {})

    def test_rejects_duplicate_rule_names(self):
        rules = [Rule("r", ALLOW), Rule("r", DENY)]
        with self.assertRaises(PolicyEvalError):
            evaluate_policy(rules, {})

    def test_rejects_non_mapping_attributes(self):
        for attrs in (None, [("a", 1)], "a=1", 3):
            with self.subTest(attrs=attrs):
                with self.assertRaises(PolicyEvalError):
                    evaluate_policy([], attrs)

    def test_rejects_bad_attribute_name(self):
        for key in ("", 1, None, ("a",)):
            with self.subTest(key=key):
                with self.assertRaises(PolicyEvalError):
                    evaluate_policy([], {key: 1})

    def test_rejects_bad_attribute_value_even_if_unused(self):
        rules = [Rule("r", ALLOW, (cond("team", "eq", "a"),))]
        for value in ([1], {"x": 1}, object(), float("nan"), float("inf"), None):
            with self.subTest(value=value):
                with self.assertRaises(PolicyEvalError):
                    evaluate_policy(rules, {"team": "a", "extra": value})

    def test_huge_int_attribute_is_accepted(self):
        decision = evaluate_policy(
            [Rule("r", ALLOW, (cond("n", "gt", 5),))], {"n": 10**400}
        )
        self.assertEqual(decision.effect, ALLOW)

    def test_rejects_wrong_entry_type_in_rules_list_after_valid_ones(self):
        rules = [Rule("ok", ALLOW), "bad"]
        with self.assertRaises(PolicyEvalError):
            evaluate_policy(rules, {})


class TestExplainDecision(unittest.TestCase):
    def setUp(self):
        self.rules = [
            Rule("deny-archived", DENY, (cond("archived", "eq", True),)),
            Rule("allow-core", ALLOW, (cond("team", "eq", "core"),)),
        ]

    def test_explains_matched_rule(self):
        text = explain_decision(evaluate_policy(self.rules, {"archived": False, "team": "core"}))
        self.assertEqual(
            text,
            "[0] skip rule 'deny-archived' (deny)\n"
            "    - archived eq: failed\n"
            "[1] MATCH rule 'allow-core' (allow)\n"
            "    - team eq: ok\n"
            "decision: allow by rule 'allow-core'",
        )

    def test_explains_default(self):
        text = explain_decision(evaluate_policy(self.rules, {}))
        self.assertTrue(text.endswith("no rule matched; default applies: deny"))

    def test_output_is_deterministic(self):
        decision = evaluate_policy(self.rules, {"team": "core"})
        self.assertEqual(explain_decision(decision), explain_decision(decision))

    def test_rejects_non_decision(self):
        for value in (None, {"effect": "allow"}, "allow"):
            with self.subTest(value=value):
                with self.assertRaises(PolicyEvalError):
                    explain_decision(value)


if __name__ == "__main__":
    unittest.main()
