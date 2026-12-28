import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_policy_eval_127 import (
    Condition,
    Decision,
    Rule,
    TraceStep,
    evaluate,
    parse_rules,
    render_trace,
)

TABLE = [
    {
        "name": "block-public-secrets",
        "effect": "deny",
        "when": [
            {"attribute": "visibility", "op": "eq", "value": "public"},
            {"attribute": "classification", "op": "in", "value": ["secret", "pii"]},
        ],
    },
    {
        "name": "allow-owners",
        "effect": "allow",
        "when": [{"attribute": "role", "op": "eq", "value": "owner"}],
    },
    {
        "name": "allow-small-reads",
        "effect": "allow",
        "when": [
            {"attribute": "action", "op": "eq", "value": "read"},
            {"attribute": "size_mb", "op": "le", "value": 100},
        ],
    },
]


class TestParseRules(unittest.TestCase):
    def test_parses_in_order(self) -> None:
        rules = parse_rules(TABLE)
        self.assertEqual(
            [r.name for r in rules],
            ["block-public-secrets", "allow-owners", "allow-small-reads"],
        )
        self.assertEqual(
            rules[0].conditions[1],
            Condition("classification", "in", ("secret", "pii")),
        )

    def test_empty_input(self) -> None:
        self.assertEqual(parse_rules([]), ())

    def test_missing_when_means_no_conditions(self) -> None:
        (rule,) = parse_rules([{"name": " catch-all ", "effect": "deny"}])
        self.assertEqual(rule, Rule("catch-all", "deny", ()))

    def test_presence_operators_take_no_value(self) -> None:
        (rule,) = parse_rules(
            [{"name": "r", "effect": "allow", "when": [{"attribute": "a", "op": "exists"}]}]
        )
        self.assertEqual(rule.conditions, (Condition("a", "exists"),))

    def test_rules_are_frozen(self) -> None:
        (rule,) = parse_rules([{"name": "r", "effect": "allow"}])
        with self.assertRaises(FrozenInstanceError):
            rule.effect = "deny"  # type: ignore[misc]

    def test_invalid_records(self) -> None:
        cases = {
            "not a list": "rules",
            "mapping input": {"name": "r", "effect": "allow"},
            "record not mapping": ["rule"],
            "unknown rule key": [{"name": "r", "effect": "allow", "extra": 1}],
            "missing name": [{"effect": "allow"}],
            "blank name": [{"name": "  ", "effect": "allow"}],
            "duplicate name": [
                {"name": "r", "effect": "allow"},
                {"name": "r", "effect": "deny"},
            ],
            "bad effect": [{"name": "r", "effect": "permit"}],
            "when not list": [{"name": "r", "effect": "allow", "when": {}}],
            "condition not mapping": [{"name": "r", "effect": "allow", "when": ["x"]}],
            "unknown condition key": [
                {"name": "r", "effect": "allow", "when": [{"attribute": "a", "op": "exists", "x": 1}]}
            ],
            "missing attribute": [
                {"name": "r", "effect": "allow", "when": [{"op": "eq", "value": 1}]}
            ],
            "bad op": [
                {"name": "r", "effect": "allow", "when": [{"attribute": "a", "op": "like", "value": 1}]}
            ],
            "missing value": [
                {"name": "r", "effect": "allow", "when": [{"attribute": "a", "op": "eq"}]}
            ],
            "value on exists": [
                {"name": "r", "effect": "allow", "when": [{"attribute": "a", "op": "exists", "value": 1}]}
            ],
            "empty in list": [
                {"name": "r", "effect": "allow", "when": [{"attribute": "a", "op": "in", "value": []}]}
            ],
            "in not list": [
                {"name": "r", "effect": "allow", "when": [{"attribute": "a", "op": "in", "value": "ab"}]}
            ],
            "in non-scalar item": [
                {"name": "r", "effect": "allow", "when": [{"attribute": "a", "op": "in", "value": [[1]]}]}
            ],
            "numeric op with string": [
                {"name": "r", "effect": "allow", "when": [{"attribute": "a", "op": "lt", "value": "5"}]}
            ],
            "numeric op with bool": [
                {"name": "r", "effect": "allow", "when": [{"attribute": "a", "op": "ge", "value": True}]}
            ],
            "eq with non-scalar": [
                {"name": "r", "effect": "allow", "when": [{"attribute": "a", "op": "eq", "value": None}]}
            ],
        }
        for label, records in cases.items():
            with self.subTest(label), self.assertRaises(ValueError):
                parse_rules(records)  # type: ignore[arg-type]

    def test_error_names_position(self) -> None:
        records = [
            {"name": "ok", "effect": "allow"},
            {"name": "bad", "effect": "allow", "when": [{"attribute": "a", "op": "nope"}]},
        ]
        with self.assertRaisesRegex(ValueError, r"rule\[1\]\.when\[0\]\.op"):
            parse_rules(records)


class TestEvaluate(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = parse_rules(TABLE)

    def test_first_match_wins(self) -> None:
        attrs = {"visibility": "public", "classification": "pii", "role": "owner"}
        decision = evaluate(self.rules, attrs)
        self.assertEqual(decision.effect, "deny")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.matched_rule, "block-public-secrets")
        self.assertEqual(
            decision.trace,
            (TraceStep(0, "block-public-secrets", True, "all conditions hold"),),
        )

    def test_trace_explains_skipped_rules(self) -> None:
        attrs = {"visibility": "private", "role": "viewer", "action": "read", "size_mb": 10}
        decision = evaluate(self.rules, attrs)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.matched_rule, "allow-small-reads")
        self.assertEqual(
            [(s.index, s.rule, s.matched, s.reason) for s in decision.trace],
            [
                (0, "block-public-secrets", False, "visibility='private' fails eq 'public'"),
                (1, "allow-owners", False, "role='viewer' fails eq 'owner'"),
                (2, "allow-small-reads", True, "all conditions hold"),
            ],
        )

    def test_default_applies_when_nothing_matches(self) -> None:
        decision = evaluate(self.rules, {})
        self.assertEqual(decision.effect, "deny")
        self.assertIsNone(decision.matched_rule)
        self.assertEqual(len(decision.trace), 3)
        self.assertTrue(all(not s.matched for s in decision.trace))
        self.assertEqual(decision.trace[0].reason, "visibility is missing")

        self.assertEqual(evaluate(self.rules, {}, default="allow").effect, "allow")

    def test_empty_rule_table(self) -> None:
        self.assertEqual(evaluate((), {"a": 1}), Decision("deny", None, ()))

    def test_unconditional_rule_matches_anything(self) -> None:
        rules = parse_rules([{"name": "all", "effect": "allow"}])
        decision = evaluate(rules, {})
        self.assertEqual(decision.matched_rule, "all")
        self.assertEqual(decision.trace[0].reason, "rule has no conditions")

    def test_numeric_boundaries(self) -> None:
        cases = [
            ("lt", 5, 4, True), ("lt", 5, 5, False),
            ("le", 5, 5, True), ("le", 5, 5.5, False),
            ("gt", 5, 6, True), ("gt", 5, 5, False),
            ("ge", 5, 5, True), ("ge", 5, 4.99, False),
            ("ge", 0, -0.0, True), ("lt", 0, -1, True),
        ]
        for op, limit, actual, expected in cases:
            rules = parse_rules(
                [{"name": "r", "effect": "allow", "when": [{"attribute": "n", "op": op, "value": limit}]}]
            )
            with self.subTest(op=op, limit=limit, actual=actual):
                self.assertEqual(evaluate(rules, {"n": actual}).allowed, expected)

    def test_numeric_op_on_non_number_does_not_match(self) -> None:
        rules = parse_rules(
            [{"name": "r", "effect": "allow", "when": [{"attribute": "n", "op": "gt", "value": 1}]}]
        )
        for actual in ("5", True, None):
            with self.subTest(actual=actual):
                decision = evaluate(rules, {"n": actual})
                self.assertFalse(decision.allowed)
                self.assertIn("is not a number", decision.trace[0].reason)

    def test_other_operators(self) -> None:
        cases = [
            ({"attribute": "a", "op": "ne", "value": "x"}, {"a": "y"}, True),
            ({"attribute": "a", "op": "ne", "value": "x"}, {"a": "x"}, False),
            ({"attribute": "a", "op": "ne", "value": "x"}, {}, False),
            ({"attribute": "a", "op": "not_in", "value": ["x"]}, {"a": "y"}, True),
            ({"attribute": "a", "op": "not_in", "value": ["x"]}, {"a": "x"}, False),
            ({"attribute": "a", "op": "exists"}, {"a": None}, True),
            ({"attribute": "a", "op": "exists"}, {}, False),
            ({"attribute": "a", "op": "missing"}, {}, True),
            ({"attribute": "a", "op": "missing"}, {"a": 0}, False),
        ]
        for condition, attrs, expected in cases:
            rules = parse_rules([{"name": "r", "effect": "allow", "when": [condition]}])
            with self.subTest(condition=condition, attrs=attrs):
                self.assertEqual(evaluate(rules, attrs).allowed, expected)

    def test_deterministic(self) -> None:
        attrs = {"role": "owner", "visibility": "public"}
        self.assertEqual(evaluate(self.rules, attrs), evaluate(self.rules, dict(reversed(attrs.items()))))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            evaluate(self.rules, {}, default="maybe")
        with self.assertRaises(ValueError):
            evaluate(self.rules, [("a", 1)])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate(self.rules, {1: "a"})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            evaluate(self.rules, {"": "a"})
        with self.assertRaises(ValueError):
            evaluate([{"name": "r", "effect": "allow"}], {})  # type: ignore[list-item]


class TestRenderTrace(unittest.TestCase):
    def test_renders_matched_rule(self) -> None:
        rules = parse_rules(TABLE)
        decision = evaluate(rules, {"visibility": "private", "role": "owner"})
        self.assertEqual(
            render_trace(decision),
            "#0 block-public-secrets: skip (visibility='private' fails eq 'public')\n"
            "#1 allow-owners: match (all conditions hold)\n"
            "=> allow by allow-owners",
        )

    def test_renders_default(self) -> None:
        self.assertEqual(render_trace(evaluate((), {})), "=> deny by default")


if __name__ == "__main__":
    unittest.main()
