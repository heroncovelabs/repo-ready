import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_policy_eval_167 import (
    Condition,
    Decision,
    PolicyError,
    Rule,
    RuleTrace,
    evaluate,
    parse_rules,
    render_trace,
)

TABLE = [
    {"id": "deny-public-secrets", "effect": "deny", "when": [
        {"attribute": "visibility", "op": "eq", "value": "public"},
        {"attribute": "classification", "op": "in", "value": ["secret", "restricted"]},
    ]},
    {"id": "allow-owner", "effect": "allow", "when": [{"attribute": "owner", "op": "exists"}]},
    {"id": "allow-small", "effect": "allow", "when": [{"attribute": "size", "op": "le", "value": 10}]},
]


class TestEvaluate(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = parse_rules(TABLE)

    def test_first_match_wins(self) -> None:
        attrs = {"visibility": "public", "classification": "secret", "owner": "alice"}
        decision = evaluate(self.rules, attrs)
        self.assertEqual(decision.effect, "deny")
        self.assertEqual(decision.rule_id, "deny-public-secrets")
        self.assertFalse(decision.allowed)
        self.assertEqual(len(decision.trace), 1)
        self.assertTrue(decision.trace[0].matched)

    def test_trace_explains_skipped_rules_in_order(self) -> None:
        decision = evaluate(self.rules, {"visibility": "private", "size": 3})
        self.assertEqual(decision.rule_id, "allow-small")
        self.assertEqual(
            decision.trace,
            (
                RuleTrace("deny-public-secrets", "deny", False, "visibility='private' fails visibility eq 'public'"),
                RuleTrace("allow-owner", "allow", False, "owner is missing"),
                RuleTrace("allow-small", "allow", True, "size=3 satisfies size <= 10"),
            ),
        )

    def test_default_applies_when_nothing_matches(self) -> None:
        decision = evaluate(self.rules, {"size": 11})
        self.assertEqual(decision, Decision("deny", None, decision.trace))
        self.assertTrue(decision.is_default)
        self.assertEqual([t.matched for t in decision.trace], [False, False, False])
        allowed = evaluate(self.rules, {"size": 11}, default_effect="allow")
        self.assertTrue(allowed.allowed)
        self.assertIsNone(allowed.rule_id)

    def test_empty_table_and_empty_attributes(self) -> None:
        self.assertEqual(evaluate([], {}), Decision("deny", None, ()))
        decision = evaluate(self.rules, {})
        self.assertTrue(decision.is_default)
        self.assertEqual(decision.trace[0].reason, "visibility is missing")

    def test_rule_without_conditions_matches_everything(self) -> None:
        rules = parse_rules([{"id": "catch-all", "effect": "allow"}])
        decision = evaluate(rules, {})
        self.assertEqual(decision.rule_id, "catch-all")
        self.assertEqual(decision.trace[0].reason, "no conditions (matches everything)")

    def test_matched_reason_joins_all_conditions(self) -> None:
        attrs = {"visibility": "public", "classification": "restricted"}
        (entry,) = evaluate(self.rules, attrs).trace
        self.assertEqual(
            entry.reason,
            "visibility='public' satisfies visibility eq 'public'; "
            "classification='restricted' satisfies classification in ('secret', 'restricted')",
        )

    def test_ordering_boundaries(self) -> None:
        cases = [
            ("lt", 10, [(9, True), (10, False)]),
            ("le", 10, [(10, True), (10.5, False)]),
            ("gt", 0, [(0, False), (0.1, True)]),
            ("ge", 0, [(0, True), (-1, False)]),
        ]
        for op, bound, samples in cases:
            rules = [Rule("r", "allow", (Condition("n", op, bound),))]
            for actual, expected in samples:
                with self.subTest(op=op, actual=actual):
                    self.assertEqual(evaluate(rules, {"n": actual}).allowed, expected)

    def test_ordering_on_non_numeric_attribute_does_not_match(self) -> None:
        rules = [Rule("r", "allow", (Condition("n", "gt", 1),))]
        for value in ("5", True):
            with self.subTest(value=value):
                decision = evaluate(rules, {"n": value})
                self.assertTrue(decision.is_default)
                self.assertIn("is not numeric", decision.trace[0].reason)

    def test_booleans_are_distinct_from_numbers(self) -> None:
        rules = [Rule("r", "allow", (Condition("flag", "eq", True),))]
        self.assertTrue(evaluate(rules, {"flag": True}).allowed)
        self.assertFalse(evaluate(rules, {"flag": 1}).allowed)
        members = [Rule("m", "allow", (Condition("n", "in", (1, 2)),))]
        self.assertFalse(evaluate(members, {"n": True}).allowed)
        self.assertTrue(evaluate(members, {"n": 1.0}).allowed)

    def test_negative_and_presence_operators(self) -> None:
        rules = [
            Rule("ne", "deny", (Condition("env", "ne", "prod"),)),
            Rule("not-in", "deny", (Condition("region", "not_in", ("eu", "us")),)),
            Rule("missing", "deny", (Condition("owner", "missing"),)),
            Rule("ok", "allow"),
        ]
        self.assertEqual(evaluate(rules, {"env": "dev"}).rule_id, "ne")
        self.assertEqual(evaluate(rules, {"env": "prod", "region": "ap"}).rule_id, "not-in")
        self.assertEqual(evaluate(rules, {"env": "prod", "region": "eu"}).rule_id, "missing")
        self.assertEqual(evaluate(rules, {"env": "prod", "region": "eu", "owner": "a"}).rule_id, "ok")

    def test_deterministic_and_accepts_generators(self) -> None:
        attrs = {"visibility": "private", "size": 50}
        first = evaluate(self.rules, attrs)
        second = evaluate(iter(self.rules), dict(reversed(list(attrs.items()))))
        self.assertEqual(first, second)
        self.assertEqual(render_trace(first), render_trace(second))

    def test_invalid_default_effect(self) -> None:
        for bad in ("", "ALLOW", None):
            with self.subTest(bad=bad), self.assertRaises(PolicyError):
                evaluate(self.rules, {}, default_effect=bad)  # type: ignore[arg-type]

    def test_default_effect_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            evaluate(self.rules, {}, "allow")  # type: ignore[misc]

    def test_invalid_attributes(self) -> None:
        for bad in (None, [("a", 1)], {"": 1}, {3: "x"}, {"a": None}, {"a": [1]}):
            with self.subTest(bad=bad), self.assertRaises(PolicyError):
                evaluate(self.rules, bad)  # type: ignore[arg-type]

    def test_invalid_rule_tables(self) -> None:
        with self.assertRaises(PolicyError):
            evaluate([{"id": "raw", "effect": "allow"}], {})  # type: ignore[list-item]
        with self.assertRaises(PolicyError):
            evaluate([Rule("dup", "allow"), Rule("dup", "deny")], {})

    def test_policy_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PolicyError, ValueError))


class TestParseRules(unittest.TestCase):
    def test_preserves_order_and_normalizes(self) -> None:
        rules = parse_rules([
            {"id": " b ", "effect": "deny", "when": ({"attribute": " env ", "op": "in", "value": ["x"]},)},
            {"id": "a", "effect": "allow", "when": []},
        ])
        self.assertEqual(
            rules,
            (Rule("b", "deny", (Condition("env", "in", ("x",)),)), Rule("a", "allow")),
        )

    def test_empty_records(self) -> None:
        self.assertEqual(parse_rules([]), ())
        self.assertEqual(parse_rules(iter(())), ())

    def test_malformed_records_raise(self) -> None:
        bad_tables = [
            "not-a-list",
            {"id": "x", "effect": "allow"},
            ["not-a-mapping"],
            [{"effect": "allow"}],
            [{"id": "  ", "effect": "allow"}],
            [{"id": "x"}],
            [{"id": "x", "effect": "permit"}],
            [{"id": "x", "effect": "allow", "extra": 1}],
            [{"id": "x", "effect": "allow"}, {"id": "x", "effect": "deny"}],
            [{"id": "x", "effect": "allow", "when": {"attribute": "a", "op": "exists"}}],
            [{"id": "x", "effect": "allow", "when": ["a"]}],
            [{"id": "x", "effect": "allow", "when": [{"op": "exists"}]}],
            [{"id": "x", "effect": "allow", "when": [{"attribute": "a"}]}],
            [{"id": "x", "effect": "allow", "when": [{"attribute": "a", "op": "exists", "x": 1}]}],
            [{"id": "x", "effect": "allow", "when": [{"attribute": "a", "op": "like", "value": "b"}]}],
        ]
        for table in bad_tables:
            with self.subTest(table=table), self.assertRaises(PolicyError):
                parse_rules(table)  # type: ignore[arg-type]

    def test_error_message_names_rule_and_condition(self) -> None:
        with self.assertRaisesRegex(PolicyError, r"rule 'r1' condition 1: .*numeric"):
            parse_rules([{"id": "r1", "effect": "allow", "when": [
                {"attribute": "a", "op": "exists"},
                {"attribute": "n", "op": "gt", "value": "5"},
            ]}])


class TestConditionValidation(unittest.TestCase):
    def test_invalid_conditions(self) -> None:
        cases = [
            ("", "eq", "x"),
            (None, "eq", "x"),
            ("a", "unknown", "x"),
            ("a", "eq", None),
            ("a", "eq", ["x"]),
            ("a", "exists", "x"),
            ("a", "in", []),
            ("a", "in", "abc"),
            ("a", "not_in", [None]),
            ("a", "lt", "5"),
            ("a", "ge", True),
        ]
        for attribute, op, value in cases:
            with self.subTest(attribute=attribute, op=op, value=value), self.assertRaises(PolicyError):
                Condition(attribute, op, value)  # type: ignore[arg-type]

    def test_invalid_rules(self) -> None:
        with self.assertRaises(PolicyError):
            Rule("r", "maybe")
        with self.assertRaises(PolicyError):
            Rule("r", "allow", ("a eq b",))  # type: ignore[arg-type]
        with self.assertRaises(PolicyError):
            Rule("r", "allow", Condition("a", "exists"))  # type: ignore[arg-type]

    def test_describe(self) -> None:
        self.assertEqual(Condition("a", "exists").describe(), "a exists")
        self.assertEqual(Condition("n", "ge", 2).describe(), "n >= 2")
        self.assertEqual(Condition("e", "not_in", ["x", "y"]).describe(), "e not_in ('x', 'y')")

    def test_dataclasses_are_frozen(self) -> None:
        decision = evaluate([Rule("r", "allow")], {})
        with self.assertRaises(FrozenInstanceError):
            decision.effect = "deny"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            decision.trace[0].matched = False  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            Rule("r", "allow").effect = "deny"  # type: ignore[misc]


class TestRenderTrace(unittest.TestCase):
    def test_renders_match(self) -> None:
        rules = parse_rules(TABLE)
        text = render_trace(evaluate(rules, {"owner": "alice"}))
        self.assertEqual(
            text,
            "ALLOW by rule allow-owner\n"
            "  [skip] deny-public-secrets (deny): visibility is missing\n"
            "  [match] allow-owner (allow): owner is present\n",
        )

    def test_renders_default(self) -> None:
        self.assertEqual(render_trace(evaluate([], {})), "DENY (default: no rule matched)\n")


if __name__ == "__main__":
    unittest.main()
