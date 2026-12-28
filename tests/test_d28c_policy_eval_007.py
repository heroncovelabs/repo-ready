import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_policy_eval_007 import (
    Decision,
    PolicyError,
    Rule,
    evaluate,
    parse_rule,
    parse_rules,
    render_trace,
)

TABLE = [
    {"id": "deny-guest", "effect": "deny", "when": {"role": "guest"}},
    {"id": "allow-eu", "effect": "allow", "when": {"region": ["eu", "uk"], "tier": 1}},
    {"id": "allow-all-admin", "effect": "allow", "when": {"role": "admin"}},
]


class TestEvaluate(unittest.TestCase):
    def test_first_match_wins(self) -> None:
        d = evaluate(parse_rules(TABLE), {"role": "guest", "region": "eu", "tier": 1})
        self.assertEqual((d.effect, d.rule_id, d.rule_index, d.allowed), ("deny", "deny-guest", 0, False))
        self.assertEqual(len(d.trace), 1)

    def test_later_match_with_trace(self) -> None:
        d = evaluate(TABLE, {"role": "user", "region": "uk", "tier": 1})
        self.assertEqual(d.rule_id, "allow-eu")
        self.assertTrue(d.allowed)
        self.assertEqual([t.matched for t in d.trace], [False, True])

    def test_default_deny_and_override(self) -> None:
        d = evaluate(TABLE, {"role": "user"})
        self.assertEqual((d.effect, d.rule_id, d.rule_index), ("deny", None, None))
        self.assertEqual(len(d.trace), 3)
        self.assertTrue(evaluate(TABLE, {}, default="allow").allowed)

    def test_empty_rules_and_empty_when(self) -> None:
        self.assertEqual(evaluate([], {}).effect, "deny")
        d = evaluate([{"id": "all", "effect": "allow"}], {})
        self.assertEqual(d.rule_id, "all")

    def test_missing_attribute_does_not_match(self) -> None:
        d = evaluate(TABLE, {"region": "eu"})
        self.assertIsNone(d.rule_id)
        self.assertIn("missing", d.trace[1].reason)

    def test_types_not_conflated(self) -> None:
        rules = [{"id": "t", "effect": "allow", "when": {"x": True}}]
        self.assertIsNone(evaluate(rules, {"x": 1}).rule_id)
        self.assertEqual(evaluate(rules, {"x": True}).rule_id, "t")
        self.assertIsNone(evaluate([{"id": "n", "effect": "allow", "when": {"x": 1}}], {"x": "1"}).rule_id)

    def test_deterministic_condition_order(self) -> None:
        a = parse_rule({"id": "r", "effect": "allow", "when": {"b": 1, "a": 2}})
        b = parse_rule({"id": "r", "effect": "allow", "when": {"a": 2, "b": 1}})
        self.assertEqual(a, b)
        attrs = {"a": 3, "b": 1}
        self.assertEqual(evaluate([a], attrs), evaluate([b], attrs))

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(PolicyError):
            evaluate(TABLE, {}, default="maybe")
        with self.assertRaises(PolicyError):
            evaluate(TABLE, [("a", 1)])  # type: ignore[arg-type]
        with self.assertRaises(PolicyError):
            evaluate(TABLE, {"a": 1.5})  # type: ignore[dict-item]
        with self.assertRaises(PolicyError):
            evaluate(TABLE, {"": 1})
        with self.assertRaises(PolicyError):
            evaluate(TABLE, {1: 1})  # type: ignore[dict-item]
        with self.assertRaises(PolicyError):
            evaluate(TABLE + TABLE[:1], {})

    def test_frozen(self) -> None:
        d = evaluate(TABLE, {})
        self.assertIsInstance(d, Decision)
        with self.assertRaises(FrozenInstanceError):
            d.effect = "allow"  # type: ignore[misc]


class TestParse(unittest.TestCase):
    def test_parse_preserves_order(self) -> None:
        rules = parse_rules(TABLE)
        self.assertEqual([r.rule_id for r in rules], ["deny-guest", "allow-eu", "allow-all-admin"])
        self.assertIsInstance(rules[0], Rule)
        self.assertEqual(parse_rules([]), [])

    def test_malformed_rules_raise(self) -> None:
        bad = [
            "x",
            None,
            {},
            {"id": "a"},
            {"effect": "allow"},
            {"id": "a", "effect": "permit"},
            {"id": "a", "effect": True},
            {"id": "", "effect": "allow"},
            {"id": " a", "effect": "allow"},
            {"id": 3, "effect": "allow"},
            {"id": "a", "effect": "allow", "extra": 1},
            {"id": "a", "effect": "allow", "when": []},
            {"id": "a", "effect": "allow", "when": {"x": []}},
            {"id": "a", "effect": "allow", "when": {"x": [1, None]}},
            {"id": "a", "effect": "allow", "when": {"x": 1.5}},
            {"id": "a", "effect": "allow", "when": {"x": {"y": 1}}},
            {"id": "a", "effect": "allow", "when": {"": 1}},
        ]
        for rec in bad:
            with self.subTest(rec=rec), self.assertRaises(PolicyError):
                parse_rules([rec])

    def test_bad_containers_and_duplicates(self) -> None:
        for bad in ("abc", {"id": "a"}, 5):
            with self.subTest(bad=bad), self.assertRaises(PolicyError):
                parse_rules(bad)  # type: ignore[arg-type]
        dup = [{"id": "a", "effect": "allow"}, {"id": "a", "effect": "deny"}]
        with self.assertRaises(PolicyError):
            parse_rules(dup)

    def test_policy_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PolicyError, ValueError))


class TestRenderTrace(unittest.TestCase):
    def test_matched(self) -> None:
        text = render_trace(evaluate(TABLE, {"role": "admin"}))
        self.assertEqual(
            text,
            "0. [skip] deny-guest (deny): 'role'='admin' not in ['guest']\n"
            "1. [skip] allow-eu (allow): attribute 'region' missing\n"
            "2. [MATCH] allow-all-admin (allow): all conditions satisfied\n"
            "Result: allow (rule allow-all-admin)\n",
        )

    def test_default(self) -> None:
        self.assertEqual(render_trace(evaluate([], {})), "Result: deny (default, no rule matched)\n")


if __name__ == "__main__":
    unittest.main()
