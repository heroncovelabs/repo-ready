import dataclasses
import unittest

from repo_ready.d28c_policy_eval_157 import (
    ALLOW,
    DENY,
    OPERATORS,
    Condition,
    Decision,
    Rule,
    TraceEntry,
    evaluate,
    format_trace,
)


def eq(attr, value):
    return Condition(attr, "eq", value)


class TestCondition(unittest.TestCase):
    def test_eq_and_ne_match_scalars(self):
        self.assertTrue(eq("team", "core").matches({"team": "core"}))
        self.assertFalse(eq("team", "core").matches({"team": "web"}))
        self.assertTrue(Condition("team", "ne", "core").matches({"team": "web"}))
        self.assertFalse(Condition("team", "ne", "core").matches({"team": "core"}))

    def test_bool_is_not_confused_with_int(self):
        self.assertFalse(eq("flag", 1).matches({"flag": True}))
        self.assertFalse(eq("flag", True).matches({"flag": 1}))
        self.assertFalse(eq("flag", False).matches({"flag": 0}))
        self.assertTrue(eq("flag", True).matches({"flag": True}))

    def test_none_equality(self):
        self.assertTrue(eq("owner", None).matches({"owner": None}))
        self.assertFalse(eq("owner", None).matches({"owner": "x"}))

    def test_in_and_not_in(self):
        cond = Condition("region", "in", ["eu", "uk"])
        self.assertEqual(cond.value, ("eu", "uk"))
        self.assertTrue(cond.matches({"region": "uk"}))
        self.assertFalse(cond.matches({"region": "us"}))
        neg = Condition("region", "not_in", frozenset({"eu"}))
        self.assertTrue(neg.matches({"region": "us"}))
        self.assertFalse(neg.matches({"region": "eu"}))

    def test_ordering_operators_on_boundaries(self):
        self.assertTrue(Condition("n", "ge", 5).matches({"n": 5}))
        self.assertFalse(Condition("n", "gt", 5).matches({"n": 5}))
        self.assertTrue(Condition("n", "le", 5.0).matches({"n": 5}))
        self.assertFalse(Condition("n", "lt", 5).matches({"n": 5}))
        self.assertTrue(Condition("n", "lt", 5).matches({"n": -10**30}))

    def test_huge_int_compares_without_overflow(self):
        big = 10**400
        self.assertTrue(Condition("n", "gt", 1.5).matches({"n": big}))
        self.assertFalse(Condition("n", "lt", 1.5).matches({"n": big}))

    def test_missing_attribute_never_matches(self):
        for op in OPERATORS:
            with self.subTest(op=op):
                if op in ("in", "not_in"):
                    value = ("a",)
                elif op in ("gt", "ge", "lt", "le"):
                    value = 1
                else:
                    value = "a"
                self.assertFalse(Condition("absent", op, value).matches({}))

    def test_ordering_on_non_numeric_resource_value_raises(self):
        with self.assertRaises(TypeError):
            Condition("n", "gt", 1).matches({"n": "5"})
        with self.assertRaises(TypeError):
            Condition("n", "lt", 1).matches({"n": True})
        with self.assertRaises(TypeError):
            Condition("n", "ge", 1).matches({"n": None})

    def test_describe(self):
        self.assertEqual(eq("a", "b").describe(), "a == 'b'")
        self.assertEqual(Condition("a", "in", ("x",)).describe(), "a in ('x',)")
        self.assertEqual(Condition("a", "not_in", ("x",)).describe(), "a not in ('x',)")

    def test_rejects_bad_attribute(self):
        with self.assertRaises(ValueError):
            Condition("", "eq", 1)
        with self.assertRaises(ValueError):
            Condition(None, "eq", 1)
        with self.assertRaises(ValueError):
            Condition(3, "eq", 1)

    def test_rejects_bad_operator(self):
        with self.assertRaises(TypeError):
            Condition("a", None, 1)
        with self.assertRaises(ValueError):
            Condition("a", "regex", 1)

    def test_membership_requires_non_empty_sequence_of_scalars(self):
        with self.assertRaises(TypeError):
            Condition("a", "in", "eu")
        with self.assertRaises(TypeError):
            Condition("a", "in", {"eu": 1})
        with self.assertRaises(ValueError):
            Condition("a", "in", [])
        with self.assertRaises(TypeError):
            Condition("a", "in", [["nested"]])
        with self.assertRaises(TypeError):
            Condition("a", "not_in", [{"k": 1}])

    def test_ordering_requires_plain_number(self):
        for bad in ("5", True, None, [1]):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    Condition("n", "gt", bad)

    def test_rejects_non_finite_floats(self):
        with self.assertRaises(ValueError):
            Condition("n", "gt", float("nan"))
        with self.assertRaises(ValueError):
            eq("n", float("inf"))
        with self.assertRaises(ValueError):
            Condition("n", "in", [float("-inf")])

    def test_rejects_unsupported_value_types(self):
        with self.assertRaises(TypeError):
            eq("n", [1])
        with self.assertRaises(TypeError):
            eq("n", {"a": 1})

    def test_is_frozen(self):
        cond = eq("a", 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            cond.value = 2  # type: ignore[misc]


class TestRule(unittest.TestCase):
    def test_defaults_and_list_conditions_become_tuple(self):
        rule = Rule("r1", ALLOW)
        self.assertEqual(rule.conditions, ())
        self.assertEqual(rule.describe(), "always")
        rule2 = Rule("r2", DENY, [eq("a", 1)])
        self.assertIsInstance(rule2.conditions, tuple)

    def test_describe_joins_conditions(self):
        rule = Rule("r", DENY, (eq("a", 1), Condition("b", "gt", 2)))
        self.assertEqual(rule.describe(), "a == 1 and b > 2")

    def test_rejects_blank_or_non_str_id(self):
        for bad in ("", "   ", None, 7):
            with self.subTest(rule_id=bad):
                with self.assertRaises((TypeError, ValueError)):
                    Rule(bad, ALLOW)

    def test_rejects_bad_effect(self):
        with self.assertRaises(ValueError):
            Rule("r", "permit")
        with self.assertRaises(TypeError):
            Rule("r", None)
        with self.assertRaises(TypeError):
            Rule("r", ["allow"])

    def test_rejects_bad_conditions(self):
        with self.assertRaises(TypeError):
            Rule("r", ALLOW, None)
        with self.assertRaises(TypeError):
            Rule("r", ALLOW, "a == 1")
        with self.assertRaises(TypeError):
            Rule("r", ALLOW, [("a", "eq", 1)])


class TestEvaluate(unittest.TestCase):
    def setUp(self):
        self.rules = (
            Rule("deny-prod-external", DENY, (eq("env", "prod"), eq("external", True))),
            Rule("allow-core", ALLOW, (Condition("team", "in", ("core", "platform")),)),
            Rule("allow-small", ALLOW, (Condition("size", "le", 10),)),
        )

    def test_first_match_wins_and_trace_stops_at_match(self):
        decision = evaluate(self.rules, {"env": "prod", "external": True, "team": "core"})
        self.assertEqual(decision.effect, DENY)
        self.assertEqual(decision.matched_rule_id, "deny-prod-external")
        self.assertFalse(decision.used_default)
        self.assertEqual(len(decision.trace), 1)
        self.assertTrue(decision.trace[0].matched)

    def test_trace_records_skipped_rules_in_order(self):
        decision = evaluate(self.rules, {"env": "dev", "team": "platform", "size": 3})
        self.assertEqual(decision.effect, ALLOW)
        self.assertEqual(decision.matched_rule_id, "allow-core")
        self.assertEqual([e.index for e in decision.trace], [0, 1])
        self.assertEqual([e.rule_id for e in decision.trace], ["deny-prod-external", "allow-core"])
        self.assertFalse(decision.trace[0].matched)
        self.assertIn("is false", decision.trace[0].reason)
        self.assertTrue(decision.trace[1].matched)
        self.assertIn("matched", decision.trace[1].reason)

    def test_missing_attribute_is_explained_in_trace(self):
        decision = evaluate(self.rules, {"size": 3})
        self.assertEqual(decision.matched_rule_id, "allow-small")
        self.assertIn("'team' is missing", decision.trace[1].reason)

    def test_default_deny_when_nothing_matches(self):
        decision = evaluate(self.rules, {"env": "dev"})
        self.assertEqual(decision.effect, DENY)
        self.assertIsNone(decision.matched_rule_id)
        self.assertTrue(decision.used_default)
        self.assertEqual(len(decision.trace), 3)
        self.assertFalse(any(e.matched for e in decision.trace))

    def test_default_effect_allow(self):
        decision = evaluate(self.rules, {}, default_effect=ALLOW)
        self.assertEqual(decision.effect, ALLOW)
        self.assertTrue(decision.used_default)

    def test_empty_rules_use_default(self):
        decision = evaluate([], {"a": 1})
        self.assertEqual(decision, Decision(DENY, None, True, ()))

    def test_empty_resource_matches_only_unconditional_rules(self):
        decision = evaluate((Rule("catch-all", ALLOW),), {})
        self.assertEqual(decision.matched_rule_id, "catch-all")
        self.assertEqual(decision.trace[0].reason, "matched: always")
        decision = evaluate(self.rules, {})
        self.assertTrue(decision.used_default)

    def test_list_rules_accepted(self):
        decision = evaluate(list(self.rules), {"size": 1})
        self.assertEqual(decision.matched_rule_id, "allow-small")

    def test_boundary_size_values(self):
        self.assertEqual(evaluate(self.rules, {"size": 10}).effect, ALLOW)
        self.assertEqual(evaluate(self.rules, {"size": 11}).effect, DENY)

    def test_deterministic_output(self):
        resource = {"env": "prod", "external": False, "team": "core", "size": 2}
        first = evaluate(self.rules, resource)
        second = evaluate(self.rules, dict(reversed(list(resource.items()))))
        self.assertEqual(first, second)
        self.assertEqual(format_trace(first), format_trace(second))

    def test_trace_entries_are_typed(self):
        decision = evaluate(self.rules, {"size": 1})
        for entry in decision.trace:
            self.assertIsInstance(entry, TraceEntry)

    def test_rejects_non_sequence_rules(self):
        with self.assertRaises(TypeError):
            evaluate(None, {})
        with self.assertRaises(TypeError):
            evaluate("rules", {})
        with self.assertRaises(TypeError):
            evaluate({"r": Rule("r", ALLOW)}, {})

    def test_rejects_non_rule_items(self):
        with self.assertRaises(TypeError):
            evaluate([{"rule_id": "r"}], {})
        with self.assertRaises(TypeError):
            evaluate([None], {})

    def test_rejects_duplicate_rule_ids(self):
        with self.assertRaises(ValueError):
            evaluate([Rule("r", ALLOW), Rule("r", DENY)], {})

    def test_rejects_non_mapping_resource(self):
        for bad in (None, [("a", 1)], "a=1", 3):
            with self.subTest(resource=bad):
                with self.assertRaises(TypeError):
                    evaluate(self.rules, bad)

    def test_rejects_malformed_resource_keys_and_values(self):
        with self.assertRaises(ValueError):
            evaluate(self.rules, {"": 1})
        with self.assertRaises(ValueError):
            evaluate(self.rules, {3: 1})
        with self.assertRaises(TypeError):
            evaluate(self.rules, {"team": ["core"]})
        with self.assertRaises(TypeError):
            evaluate(self.rules, {"team": {"x": 1}})
        with self.assertRaises(ValueError):
            evaluate(self.rules, {"size": float("nan")})

    def test_malformed_value_is_error_only_when_reached(self):
        # The first rule matches, so the later numeric check is never reached.
        rules = (Rule("any", ALLOW), Rule("size", DENY, (Condition("size", "gt", 1),)))
        self.assertEqual(evaluate(rules, {"size": "big"}).matched_rule_id, "any")
        with self.assertRaises(TypeError):
            evaluate(rules[1:], {"size": "big"})

    def test_rejects_bad_default_effect(self):
        for bad in ("permit", None, True, 0):
            with self.subTest(default=bad):
                with self.assertRaises((TypeError, ValueError)):
                    evaluate(self.rules, {}, default_effect=bad)

    def test_huge_int_resource_value_is_accepted(self):
        decision = evaluate((Rule("big", ALLOW, (Condition("n", "gt", 0),)),), {"n": 10**500})
        self.assertEqual(decision.effect, ALLOW)


class TestFormatTrace(unittest.TestCase):
    def test_lines_for_match(self):
        rules = (Rule("a", DENY, (eq("x", 1),)), Rule("b", ALLOW))
        lines = format_trace(evaluate(rules, {"x": 2}))
        self.assertEqual(
            lines,
            ("0: a (deny) skipped: x == 1 is false", "1: b (allow) matched: always",
             "result: allow by b"),
        )

    def test_lines_for_default(self):
        lines = format_trace(evaluate((), {}))
        self.assertEqual(lines, ("default: deny",))

    def test_rejects_non_decision(self):
        with self.assertRaises(TypeError):
            format_trace({"effect": "allow"})
        with self.assertRaises(TypeError):
            format_trace(None)


if __name__ == "__main__":
    unittest.main()
