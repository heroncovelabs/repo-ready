import math
import unittest

from repo_ready.d28c_policy_eval_047 import (
    Condition,
    Decision,
    PolicyError,
    PolicyRule,
    evaluate,
    evaluate_batch,
    explain,
    parse_rules,
)


def eq(attr, value):
    return Condition(attr, "eq", value)


RULES = (
    PolicyRule("deny-prod-guest", "deny", (eq("env", "prod"), eq("role", "guest"))),
    PolicyRule("allow-prod", "allow", (eq("env", "prod"),)),
    PolicyRule("allow-all", "allow"),
)


class TestHappyPath(unittest.TestCase):
    def test_first_match_wins(self) -> None:
        d = evaluate(RULES, {"env": "prod", "role": "guest"})
        self.assertEqual(d.effect, "deny")
        self.assertEqual(d.rule_id, "deny-prod-guest")
        self.assertFalse(d.used_default)

    def test_later_rule_applies_when_earlier_fails(self) -> None:
        d = evaluate(RULES, {"env": "prod", "role": "admin"})
        self.assertEqual((d.effect, d.rule_id), ("allow", "allow-prod"))

    def test_catch_all_rule_matches_everything(self) -> None:
        d = evaluate(RULES, {"env": "dev"})
        self.assertEqual((d.effect, d.rule_id), ("allow", "allow-all"))

    def test_trace_stops_at_matching_rule(self) -> None:
        d = evaluate(RULES, {"env": "prod", "role": "admin"})
        self.assertEqual([s.rule_id for s in d.trace], ["deny-prod-guest", "allow-prod"])
        self.assertEqual([s.matched for s in d.trace], [False, True])

    def test_trace_reasons_record_each_condition(self) -> None:
        d = evaluate(RULES, {"env": "prod", "role": "admin"})
        self.assertEqual(len(d.trace[0].reasons), 2)
        self.assertIn("fails", d.trace[0].reasons[1])
        self.assertIn("holds", d.trace[0].reasons[0])

    def test_default_applies_when_nothing_matches(self) -> None:
        d = evaluate([PolicyRule("r", "allow", (eq("env", "prod"),))], {"env": "dev"})
        self.assertEqual(d.effect, "deny")
        self.assertIsNone(d.rule_id)
        self.assertTrue(d.used_default)
        self.assertEqual(len(d.trace), 1)

    def test_custom_default(self) -> None:
        d = evaluate([], {}, default="allow")
        self.assertEqual((d.effect, d.rule_id, d.trace), ("allow", None, ()))

    def test_membership_operators(self) -> None:
        rules = [
            PolicyRule("in", "allow", (Condition("region", "in", ("eu", "us")),)),
            PolicyRule("not-in", "deny", (Condition("tier", "not_in", ("gold",)),)),
        ]
        self.assertEqual(evaluate(rules, {"region": "us", "tier": "gold"}).rule_id, "in")
        self.assertEqual(evaluate(rules, {"region": "ap", "tier": "silver"}).rule_id, "not-in")
        self.assertEqual(evaluate(rules, {"region": "ap", "tier": "gold"}).effect, "deny")

    def test_ne_operator(self) -> None:
        rules = [PolicyRule("r", "allow", (Condition("env", "ne", "prod"),))]
        self.assertEqual(evaluate(rules, {"env": "dev"}).effect, "allow")
        self.assertEqual(evaluate(rules, {"env": "prod"}).effect, "deny")

    def test_ordering_operators_on_numbers(self) -> None:
        cases = [
            ("lt", 5, 4, True), ("lt", 5, 5, False),
            ("le", 5, 5, True), ("le", 5, 6, False),
            ("gt", 5, 6, True), ("gt", 5, 5, False),
            ("ge", 5, 5, True), ("ge", 5, 4, False),
        ]
        for op, bound, actual, expected in cases:
            with self.subTest(op=op, actual=actual):
                rules = [PolicyRule("r", "allow", (Condition("size", op, bound),))]
                got = evaluate(rules, {"size": actual}).rule_id == "r"
                self.assertEqual(got, expected)

    def test_ordering_on_strings(self) -> None:
        rules = [PolicyRule("r", "allow", (Condition("v", "ge", "b"),))]
        self.assertEqual(evaluate(rules, {"v": "c"}).effect, "allow")
        self.assertEqual(evaluate(rules, {"v": "a"}).effect, "deny")

    def test_float_and_int_compare_numerically(self) -> None:
        rules = [PolicyRule("r", "allow", (Condition("x", "lt", 2.5),))]
        self.assertEqual(evaluate(rules, {"x": 2}).effect, "allow")
        self.assertEqual(evaluate(rules, {"x": 2.5}).effect, "deny")

    def test_none_equality(self) -> None:
        rules = [PolicyRule("r", "allow", (eq("owner", None),))]
        self.assertEqual(evaluate(rules, {"owner": None}).effect, "allow")
        self.assertEqual(evaluate(rules, {"owner": ""}).effect, "deny")

    def test_bool_equality(self) -> None:
        rules = [PolicyRule("r", "allow", (eq("public", True),))]
        self.assertEqual(evaluate(rules, {"public": True}).effect, "allow")
        self.assertEqual(evaluate(rules, {"public": False}).effect, "deny")

    def test_explain_renders_trace(self) -> None:
        d = evaluate(RULES, {"env": "prod", "role": "admin"})
        text = explain(d)
        self.assertEqual(text, explain(d))
        self.assertIn("deny-prod-guest: skip (deny)", text)
        self.assertIn("allow-prod: MATCH (allow)", text)
        self.assertTrue(text.endswith("decision: allow by allow-prod"))

    def test_explain_default(self) -> None:
        text = explain(evaluate([], {}))
        self.assertEqual(text, "no rule matched; default deny")


class TestEdgeCases(unittest.TestCase):
    def test_empty_table_and_empty_resource(self) -> None:
        d = evaluate((), {})
        self.assertEqual(d.effect, "deny")
        self.assertEqual(d.trace, ())

    def test_missing_attribute_does_not_match(self) -> None:
        d = evaluate([PolicyRule("r", "allow", (eq("env", "prod"),))], {})
        self.assertEqual(d.effect, "deny")
        self.assertIn("missing", d.trace[0].reasons[0])

    def test_missing_attribute_is_skipped_by_ne_too(self) -> None:
        rules = [PolicyRule("r", "allow", (Condition("env", "ne", "prod"),))]
        self.assertEqual(evaluate(rules, {}).effect, "deny")

    def test_different_kinds_never_equal(self) -> None:
        rules = [PolicyRule("r", "allow", (eq("n", 1),))]
        self.assertEqual(evaluate(rules, {"n": True}).effect, "deny")
        self.assertEqual(evaluate(rules, {"n": "1"}).effect, "deny")
        self.assertEqual(evaluate(rules, {"n": None}).effect, "deny")

    def test_ordering_against_incomparable_value_does_not_match(self) -> None:
        rules = [PolicyRule("r", "allow", (Condition("n", "lt", 5),))]
        d = evaluate(rules, {"n": "3"})
        self.assertEqual(d.effect, "deny")
        self.assertIn("not comparable", d.trace[0].reasons[0])

    def test_ordering_against_bool_does_not_match(self) -> None:
        rules = [PolicyRule("r", "allow", (Condition("n", "lt", 5),))]
        self.assertEqual(evaluate(rules, {"n": True}).effect, "deny")

    def test_large_integers_compare_exactly(self) -> None:
        big = 10**400
        rules = [PolicyRule("r", "allow", (Condition("n", "gt", big),))]
        self.assertEqual(evaluate(rules, {"n": big + 1}).effect, "allow")
        self.assertEqual(evaluate(rules, {"n": big}).effect, "deny")

    def test_boundary_float_values(self) -> None:
        rules = [PolicyRule("r", "allow", (Condition("n", "le", 1.7976931348623157e308),))]
        self.assertEqual(evaluate(rules, {"n": 1.0}).effect, "allow")

    def test_empty_string_attribute_value_is_legal(self) -> None:
        rules = [PolicyRule("r", "allow", (eq("name", ""),))]
        self.assertEqual(evaluate(rules, {"name": ""}).effect, "allow")

    def test_empty_membership_tuple(self) -> None:
        inn = [PolicyRule("r", "allow", (Condition("a", "in", ()),))]
        nin = [PolicyRule("r", "allow", (Condition("a", "not_in", ()),))]
        self.assertEqual(evaluate(inn, {"a": 1}).effect, "deny")
        self.assertEqual(evaluate(nin, {"a": 1}).effect, "allow")

    def test_parse_rules_converts_list_values_to_tuples(self) -> None:
        rules = parse_rules([
            {"id": "r", "effect": "allow",
             "conditions": [{"attribute": "a", "operator": "in", "value": ["x", "y"]}]},
        ])
        self.assertEqual(rules[0].conditions[0].value, ("x", "y"))
        self.assertEqual(evaluate(rules, {"a": "y"}).effect, "allow")

    def test_parse_rules_without_conditions_is_catch_all(self) -> None:
        rules = parse_rules([{"id": "all", "effect": "allow"}])
        self.assertEqual(rules, (PolicyRule("all", "allow", ()),))

    def test_batch_sorted_by_id(self) -> None:
        rules = [PolicyRule("r", "allow", (eq("env", "prod"),))]
        out = evaluate_batch(rules, [{"id": "b", "env": "prod"}, {"id": "a", "env": "dev"}])
        self.assertEqual([rid for rid, _ in out], ["a", "b"])
        self.assertEqual(out[0][1].effect, "deny")
        self.assertEqual(out[1][1].effect, "allow")

    def test_batch_empty_resources(self) -> None:
        self.assertEqual(evaluate_batch(RULES, []), ())

    def test_batch_output_is_deterministic(self) -> None:
        resources = [{"id": "z", "env": "prod"}, {"id": "m", "env": "dev"}]
        self.assertEqual(evaluate_batch(RULES, resources), evaluate_batch(RULES, resources[::-1]))

    def test_decisions_are_immutable(self) -> None:
        d = evaluate(RULES, {"env": "dev"})
        with self.assertRaises(AttributeError):
            d.effect = "deny"  # type: ignore[misc]
        self.assertIsInstance(d, Decision)

    def test_rules_are_hashable_and_comparable(self) -> None:
        self.assertEqual(RULES[0], PolicyRule("deny-prod-guest", "deny", (eq("env", "prod"), eq("role", "guest"))))
        self.assertEqual(hash(RULES[2]), hash(PolicyRule("allow-all", "allow")))

    def test_input_is_not_mutated(self) -> None:
        resource = {"env": "prod", "role": "guest"}
        evaluate(RULES, resource)
        self.assertEqual(resource, {"env": "prod", "role": "guest"})


class TestInvalidInput(unittest.TestCase):
    def assertPolicyError(self, fn, *args, **kwargs) -> None:
        with self.assertRaises(PolicyError):
            fn(*args, **kwargs)

    def test_policy_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PolicyError, ValueError))

    def test_rule_id_must_be_nonempty_string(self) -> None:
        for bad in ("", None, 3, ["r"]):
            with self.subTest(bad=bad):
                self.assertPolicyError(PolicyRule, bad, "allow")

    def test_effect_must_be_known(self) -> None:
        for bad in ("Allow", "permit", None, ["allow"]):
            with self.subTest(bad=bad):
                self.assertPolicyError(PolicyRule, "r", bad)

    def test_conditions_must_be_tuple_of_condition(self) -> None:
        self.assertPolicyError(PolicyRule, "r", "allow", [eq("a", 1)])
        self.assertPolicyError(PolicyRule, "r", "allow", (("a", "eq", 1),))

    def test_condition_attribute_validation(self) -> None:
        for bad in ("", None, 1):
            with self.subTest(bad=bad):
                self.assertPolicyError(Condition, bad, "eq", 1)

    def test_condition_operator_validation(self) -> None:
        for bad in ("=", "EQ", None, ["eq"]):
            with self.subTest(bad=bad):
                self.assertPolicyError(Condition, "a", bad, 1)

    def test_membership_requires_tuple(self) -> None:
        self.assertPolicyError(Condition, "a", "in", ["x"])
        self.assertPolicyError(Condition, "a", "not_in", "x")

    def test_scalar_operator_rejects_tuple(self) -> None:
        self.assertPolicyError(Condition, "a", "eq", ("x",))

    def test_membership_items_must_be_scalars(self) -> None:
        self.assertPolicyError(Condition, "a", "in", (["nested"],))

    def test_ordering_requires_number_or_string(self) -> None:
        self.assertPolicyError(Condition, "a", "lt", None)
        self.assertPolicyError(Condition, "a", "ge", True)
        self.assertPolicyError(Condition, "a", "gt", [1])

    def test_non_finite_floats_rejected(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad):
                self.assertPolicyError(Condition, "a", "eq", bad)
                self.assertPolicyError(evaluate, [], {"a": bad})

    def test_unsupported_scalar_types_rejected(self) -> None:
        for bad in ([1], {"x": 1}, object(), b"raw", 1 + 2j):
            with self.subTest(bad=bad):
                self.assertPolicyError(Condition, "a", "eq", bad)
                self.assertPolicyError(evaluate, [], {"a": bad})

    def test_rules_must_be_sequence_of_policy_rules(self) -> None:
        self.assertPolicyError(evaluate, "allow", {})
        self.assertPolicyError(evaluate, None, {})
        self.assertPolicyError(evaluate, [{"id": "r"}], {})
        self.assertPolicyError(evaluate, [PolicyRule("r", "allow"), "x"], {})

    def test_duplicate_rule_ids_rejected(self) -> None:
        rules = [PolicyRule("r", "allow"), PolicyRule("r", "deny")]
        self.assertPolicyError(evaluate, rules, {})

    def test_resource_must_be_mapping(self) -> None:
        for bad in (None, [("env", "prod")], "env=prod"):
            with self.subTest(bad=bad):
                self.assertPolicyError(evaluate, RULES, bad)

    def test_resource_keys_must_be_nonempty_strings(self) -> None:
        self.assertPolicyError(evaluate, RULES, {"": 1})
        self.assertPolicyError(evaluate, RULES, {1: "x"})

    def test_default_must_be_known_effect(self) -> None:
        for bad in ("", "Deny", None, True):
            with self.subTest(bad=bad):
                self.assertPolicyError(evaluate, RULES, {}, default=bad)

    def test_batch_requires_sequence_of_mappings(self) -> None:
        self.assertPolicyError(evaluate_batch, RULES, "abc")
        self.assertPolicyError(evaluate_batch, RULES, None)
        self.assertPolicyError(evaluate_batch, RULES, [["id", "a"]])

    def test_batch_requires_string_id(self) -> None:
        for bad in ([{"env": "prod"}], [{"id": "", "env": "x"}], [{"id": 7}], [{"id": ["a"]}]):
            with self.subTest(bad=bad):
                self.assertPolicyError(evaluate_batch, RULES, bad)

    def test_batch_rejects_duplicate_ids(self) -> None:
        self.assertPolicyError(evaluate_batch, RULES, [{"id": "a"}, {"id": "a"}])

    def test_batch_validates_rules(self) -> None:
        self.assertPolicyError(evaluate_batch, [PolicyRule("r", "allow"), PolicyRule("r", "deny")], [{"id": "a"}])

    def test_explain_requires_decision(self) -> None:
        self.assertPolicyError(explain, {"effect": "allow"})
        self.assertPolicyError(explain, None)

    def test_parse_rules_requires_sequence_of_mappings(self) -> None:
        self.assertPolicyError(parse_rules, "abc")
        self.assertPolicyError(parse_rules, None)
        self.assertPolicyError(parse_rules, [PolicyRule("r", "allow")])

    def test_parse_rules_requires_id_and_effect(self) -> None:
        self.assertPolicyError(parse_rules, [{"effect": "allow"}])
        self.assertPolicyError(parse_rules, [{"id": "r"}])

    def test_parse_rules_rejects_unknown_keys(self) -> None:
        self.assertPolicyError(parse_rules, [{"id": "r", "effect": "allow", "extra": 1}])
        self.assertPolicyError(
            parse_rules,
            [{"id": "r", "effect": "allow",
              "conditions": [{"attribute": "a", "operator": "eq", "value": 1, "x": 0}]}],
        )

    def test_parse_rules_rejects_malformed_conditions(self) -> None:
        self.assertPolicyError(parse_rules, [{"id": "r", "effect": "allow", "conditions": "eq"}])
        self.assertPolicyError(parse_rules, [{"id": "r", "effect": "allow", "conditions": [None]}])
        self.assertPolicyError(
            parse_rules, [{"id": "r", "effect": "allow", "conditions": [{"attribute": "a", "operator": "eq"}]}]
        )

    def test_parse_rules_list_value_only_for_membership(self) -> None:
        self.assertPolicyError(
            parse_rules,
            [{"id": "r", "effect": "allow",
              "conditions": [{"attribute": "a", "operator": "eq", "value": [1]}]}],
        )

    def test_parse_rules_rejects_bad_record_values(self) -> None:
        self.assertPolicyError(parse_rules, [{"id": "r", "effect": "maybe"}])
        self.assertPolicyError(parse_rules, [{"id": "", "effect": "allow"}])

    def test_parse_rules_rejects_duplicate_ids(self) -> None:
        self.assertPolicyError(parse_rules, [{"id": "r", "effect": "allow"}, {"id": "r", "effect": "deny"}])


if __name__ == "__main__":
    unittest.main()
