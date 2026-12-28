import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_policy_eval_087 import (
    Condition,
    Decision,
    Rule,
    TraceStep,
    evaluate,
    parse_rules,
)

TABLE = [
    {"name": "block-banned", "effect": "deny", "when": [{"attr": "banned", "op": "eq", "value": True}]},
    {
        "name": "admins",
        "effect": "allow",
        "when": [{"attr": "role", "op": "in", "value": ["admin", "owner"]}],
    },
    {
        "name": "business-hours",
        "effect": "allow",
        "when": [
            {"attr": "hour", "op": "ge", "value": 9},
            {"attr": "hour", "op": "lt", "value": 17},
        ],
    },
]


class TestParseRules(unittest.TestCase):
    def test_preserves_order_and_converts_lists(self) -> None:
        rules = parse_rules(TABLE)
        self.assertEqual([r.name for r in rules], ["block-banned", "admins", "business-hours"])
        self.assertEqual(rules[1].conditions, (Condition("role", "in", ("admin", "owner")),))
        self.assertEqual(len(rules[2].conditions), 2)

    def test_empty_table_and_missing_when(self) -> None:
        self.assertEqual(parse_rules([]), ())
        (rule,) = parse_rules([{"name": "all", "effect": "deny"}])
        self.assertEqual(rule.conditions, ())

    def test_missing_value_defaults_to_none(self) -> None:
        (rule,) = parse_rules([{"name": "r", "effect": "allow", "when": [{"attr": "a", "op": "eq"}]}])
        self.assertIsNone(rule.conditions[0].value)

    def test_malformed_records(self) -> None:
        cases = [
            ["not a mapping"],
            [{"name": "r", "effect": "allow", "extra": 1}],
            [{"name": "", "effect": "allow"}],
            [{"name": "  ", "effect": "allow"}],
            [{"effect": "allow"}],
            [{"name": "r", "effect": "permit"}],
            [{"name": "r"}],
            [{"name": "r", "effect": "allow", "when": "role"}],
            [{"name": "r", "effect": "allow", "when": ["role"]}],
            [{"name": "r", "effect": "allow", "when": [{"op": "eq", "value": 1}]}],
            [{"name": "r", "effect": "allow", "when": [{"attr": "a", "value": 1}]}],
            [{"name": "r", "effect": "allow", "when": [{"attr": "a", "op": "eq", "x": 1}]}],
            [{"name": "a", "effect": "allow"}, {"name": "a", "effect": "deny"}],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(ValueError):
                parse_rules(records)

    def test_error_names_offending_record(self) -> None:
        with self.assertRaisesRegex(ValueError, r"rule #1 condition #0"):
            parse_rules([{"name": "ok", "effect": "allow"}, {"name": "bad", "effect": "allow", "when": [3]}])


class TestConditionValidation(unittest.TestCase):
    def test_invalid_conditions(self) -> None:
        cases = [
            ("", "eq", 1),
            (3, "eq", 1),
            ("a", "like", "x"),
            ("a", "in", ()),
            ("a", "in", "abc"),
            ("a", "not_in", ([1],)),
            ("a", "lt", None),
            ("a", "ge", True),
            ("a", "eq", [1]),
            ("a", "eq", {"k": 1}),
        ]
        for attr, op, value in cases:
            with self.subTest(attr=attr, op=op, value=value), self.assertRaises(ValueError):
                Condition(attr, op, value)  # type: ignore[arg-type]

    def test_rule_rejects_non_condition_entries(self) -> None:
        with self.assertRaises(ValueError):
            Rule("r", "allow", ("a eq 1",))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Rule("r", "allow", [Condition("a", "eq", 1)])  # type: ignore[arg-type]

    def test_dataclasses_are_frozen(self) -> None:
        rule = Rule("r", "allow")
        with self.assertRaises(FrozenInstanceError):
            rule.effect = "deny"  # type: ignore[misc]


class TestConditionHolds(unittest.TestCase):
    def test_equality_is_type_strict(self) -> None:
        self.assertTrue(Condition("a", "eq", 1).holds(1))
        self.assertTrue(Condition("a", "eq", 1).holds(1.0))
        self.assertFalse(Condition("a", "eq", 1).holds(True))
        self.assertFalse(Condition("a", "eq", True).holds(1))
        self.assertFalse(Condition("a", "eq", "1").holds(1))
        self.assertTrue(Condition("a", "eq", None).holds(None))
        self.assertTrue(Condition("a", "ne", 1).holds(True))

    def test_membership(self) -> None:
        cond = Condition("a", "in", ("x", 2))
        self.assertTrue(cond.holds("x"))
        self.assertTrue(cond.holds(2))
        self.assertFalse(cond.holds("2"))
        self.assertTrue(Condition("a", "not_in", ("x",)).holds("y"))
        self.assertFalse(Condition("a", "not_in", ("x",)).holds("x"))

    def test_ordered_boundaries(self) -> None:
        self.assertTrue(Condition("a", "ge", 9).holds(9))
        self.assertFalse(Condition("a", "gt", 9).holds(9))
        self.assertTrue(Condition("a", "le", 9).holds(9))
        self.assertFalse(Condition("a", "lt", 9).holds(9))
        self.assertTrue(Condition("a", "lt", "m").holds("a"))

    def test_ordered_mismatched_kinds_never_hold(self) -> None:
        self.assertFalse(Condition("a", "lt", 5).holds("1"))
        self.assertFalse(Condition("a", "gt", "a").holds(5))
        self.assertFalse(Condition("a", "ge", 0).holds(True))
        self.assertFalse(Condition("a", "ge", 0).holds(None))


class TestEvaluate(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = parse_rules(TABLE)

    def test_first_match_wins(self) -> None:
        decision = evaluate(self.rules, {"banned": True, "role": "admin", "hour": 10})
        self.assertEqual(decision.effect, "deny")
        self.assertEqual(decision.rule, "block-banned")
        self.assertFalse(decision.allowed)
        self.assertEqual(len(decision.trace), 1)

    def test_trace_records_skipped_rules_in_order(self) -> None:
        decision = evaluate(self.rules, {"banned": False, "role": "dev", "hour": 9})
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.rule, "business-hours")
        self.assertEqual(
            decision.trace,
            (
                TraceStep(0, "block-banned", False, "rule 0 'block-banned' skipped: banned eq True failed (actual False)"),
                TraceStep(1, "admins", False, "rule 1 'admins' skipped: role in ['admin', 'owner'] failed (actual 'dev')"),
                TraceStep(2, "business-hours", True, "rule 2 'business-hours' matched (allow): hour ge 9; hour lt 17"),
            ),
        )

    def test_missing_attribute_fails_condition(self) -> None:
        decision = evaluate(self.rules, {"role": "owner"})
        self.assertEqual(decision.rule, "admins")
        self.assertIn("attribute missing", decision.trace[0].reason)

    def test_missing_attribute_fails_negative_operators(self) -> None:
        rules = (Rule("not-guest", "allow", (Condition("role", "ne", "guest"),)),)
        self.assertEqual(evaluate(rules, {}).rule, None)

    def test_default_when_nothing_matches(self) -> None:
        attributes = {"banned": False, "role": "dev", "hour": 17}
        decision = evaluate(self.rules, attributes)
        self.assertEqual((decision.effect, decision.rule), ("deny", None))
        self.assertEqual([s.matched for s in decision.trace], [False, False, False])
        self.assertIn("hour lt 17 failed (actual 17)", decision.trace[2].reason)
        self.assertEqual(evaluate(self.rules, attributes, default="allow").effect, "allow")

    def test_empty_inputs(self) -> None:
        self.assertEqual(evaluate([], {}), Decision("deny", None, ()))
        self.assertEqual(evaluate((), {"a": 1}, default="allow"), Decision("allow", None, ()))

    def test_unconditional_rule_matches_everything(self) -> None:
        rules = parse_rules([{"name": "catch-all", "effect": "allow"}, {"name": "never", "effect": "deny"}])
        decision = evaluate(rules, {})
        self.assertEqual(decision.rule, "catch-all")
        self.assertEqual(decision.trace[0].reason, "rule 0 'catch-all' matched (allow): no conditions")

    def test_explain(self) -> None:
        decision = evaluate(self.rules, {"banned": False, "role": "admin"})
        self.assertEqual(
            decision.explain(),
            "rule 0 'block-banned' skipped: banned eq True failed (actual False)\n"
            "rule 1 'admins' matched (allow): role in ['admin', 'owner']\n"
            "decision 'allow' by rule 'admins'",
        )
        self.assertEqual(evaluate([], {}).explain(), "no rule matched; default 'deny'")

    def test_deterministic(self) -> None:
        attributes = {"hour": 12, "role": "dev", "banned": False}
        first = evaluate(self.rules, attributes)
        reordered = evaluate(self.rules, dict(reversed(list(attributes.items()))))
        self.assertEqual(first, reordered)
        self.assertEqual(first.explain(), reordered.explain())

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            evaluate(self.rules, {}, default="permit")
        with self.assertRaises(ValueError):
            evaluate(self.rules, [("role", "admin")])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate(self.rules, {1: "x"})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            evaluate(self.rules, {"tags": ["a"]})
        with self.assertRaisesRegex(ValueError, r"rules\[1\]"):
            evaluate([Rule("all", "allow"), {"name": "raw"}], {})  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
