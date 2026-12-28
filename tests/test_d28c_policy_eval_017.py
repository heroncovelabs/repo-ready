import unittest

from repo_ready.d28c_policy_eval_017 import (
    Decision,
    PolicyError,
    Rule,
    evaluate,
    parse_rules,
)


class TestParse(unittest.TestCase):
    def test_parse_order_and_sorted_match(self) -> None:
        rules = parse_rules(
            [
                {"id": "b", "effect": "deny", "match": {"z": 1, "a": "x"}},
                {"id": "a", "effect": "allow"},
            ]
        )
        self.assertEqual([r.rule_id for r in rules], ["b", "a"])
        self.assertEqual(rules[0].match, (("a", "x"), ("z", 1)))
        self.assertEqual(rules[1].match, ())

    def test_empty(self) -> None:
        self.assertEqual(parse_rules([]), ())

    def test_invalid(self) -> None:
        bad = [
            "abc",
            {"id": "a"},
            [1],
            [{"id": "a", "effect": "allow", "extra": 1}],
            [{"effect": "allow"}],
            [{"id": "a", "effect": "maybe"}],
            [{"id": "", "effect": "allow"}],
            [{"id": " a", "effect": "allow"}],
            [{"id": "a", "effect": "allow", "match": []}],
            [{"id": "a", "effect": "allow", "match": {"k": 1.5}}],
            [{"id": "a", "effect": "allow", "match": {"": 1}}],
            [{"id": "a", "effect": "allow", "match": {1: 1}}],
            [{"id": "a", "effect": "allow"}, {"id": "a", "effect": "deny"}],
            None,
        ]
        for records in bad:
            with self.subTest(records=records):
                with self.assertRaises(PolicyError):
                    parse_rules(records)


class TestRule(unittest.TestCase):
    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            Rule("r", "allow", (("a", 1), ("a", 2)))

    def test_bad_match_shape(self) -> None:
        for match in ([("a", 1)], (("a",),), ("ab",)):
            with self.subTest(match=match):
                with self.assertRaises(PolicyError):
                    Rule("r", "allow", match)


class TestEvaluate(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = parse_rules(
            [
                {"id": "deny-secret", "effect": "deny", "match": {"tier": "secret"}},
                {"id": "allow-team", "effect": "allow", "match": {"team": "core", "active": True}},
                {"id": "deny-all", "effect": "deny"},
            ]
        )

    def test_first_match_allow_with_trace(self) -> None:
        d = evaluate(self.rules, {"tier": "open", "team": "core", "active": True})
        self.assertIsInstance(d, Decision)
        self.assertTrue(d.allowed)
        self.assertEqual(d.rule_id, "allow-team")
        self.assertEqual([t.rule_id for t in d.trace], ["deny-secret", "allow-team"])
        self.assertEqual([t.matched for t in d.trace], [False, True])
        self.assertIn("allow-team", d.explanation)

    def test_first_match_wins_over_later(self) -> None:
        d = evaluate(self.rules, {"tier": "secret", "team": "core", "active": True})
        self.assertFalse(d.allowed)
        self.assertEqual(d.rule_id, "deny-secret")
        self.assertEqual(len(d.trace), 1)

    def test_catch_all(self) -> None:
        d = evaluate(self.rules, {})
        self.assertEqual(d.rule_id, "deny-all")
        self.assertEqual(d.trace[0].reason, "attribute 'tier' is missing")
        self.assertEqual(d.trace[2].reason, "catch-all rule")

    def test_default_deny_empty_rules(self) -> None:
        d = evaluate([], {"a": 1})
        self.assertFalse(d.allowed)
        self.assertIsNone(d.rule_id)
        self.assertEqual(d.trace, ())
        self.assertIn("default", d.explanation)

    def test_bool_not_int(self) -> None:
        rules = [Rule("r", "allow", (("n", 1),))]
        self.assertTrue(evaluate(rules, {"n": 1}).allowed)
        self.assertFalse(evaluate(rules, {"n": True}).allowed)

    def test_deterministic(self) -> None:
        attrs = {"team": "core", "active": True}
        self.assertEqual(evaluate(self.rules, attrs), evaluate(self.rules, attrs))

    def test_invalid_inputs(self) -> None:
        cases = [
            (self.rules, [("a", 1)]),
            (self.rules, {"a": None}),
            (self.rules, {"a": 1.0}),
            (self.rules, {"": 1}),
            (self.rules, {1: 1}),
            (["x"], {}),
            ("abc", {}),
            (None, {}),
            ([Rule("r", "allow"), Rule("r", "deny")], {}),
        ]
        for rules, attrs in cases:
            with self.subTest(rules=rules, attrs=attrs):
                with self.assertRaises(PolicyError):
                    evaluate(rules, attrs)


if __name__ == "__main__":
    unittest.main()
