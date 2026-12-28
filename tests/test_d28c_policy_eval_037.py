import dataclasses
import unittest

from repo_ready.d28c_policy_eval_037 import (
    Condition,
    Decision,
    Effect,
    Policy,
    PolicyError,
    Rule,
    RuleTrace,
    evaluate,
    parse_condition,
    parse_effect,
    parse_policy,
    parse_rule,
)

ALLOW = Effect.ALLOW
DENY = Effect.DENY


def cond(attribute, op, value):
    return Condition(attribute, op, value)


class TestCondition(unittest.TestCase):
    def check(self, condition, attributes):
        return condition.check(attributes) is None

    def test_equality(self) -> None:
        self.assertTrue(self.check(cond("env", "eq", "prod"), {"env": "prod"}))
        self.assertFalse(self.check(cond("env", "eq", "prod"), {"env": "dev"}))
        self.assertTrue(self.check(cond("env", "ne", "prod"), {"env": "dev"}))
        self.assertFalse(self.check(cond("env", "ne", "prod"), {"env": "prod"}))

    def test_int_and_float_compare_equal(self) -> None:
        self.assertTrue(self.check(cond("n", "eq", 1), {"n": 1.0}))

    def test_bool_never_equals_number(self) -> None:
        self.assertFalse(self.check(cond("flag", "eq", True), {"flag": 1}))
        self.assertFalse(self.check(cond("n", "eq", 0), {"n": False}))
        self.assertTrue(self.check(cond("flag", "eq", False), {"flag": False}))
        self.assertFalse(self.check(cond("flag", "in", [1, 2]), {"flag": True}))

    def test_membership(self) -> None:
        self.assertTrue(self.check(cond("r", "in", ["eu", "us"]), {"r": "us"}))
        self.assertFalse(self.check(cond("r", "in", ["eu", "us"]), {"r": "ap"}))
        self.assertTrue(self.check(cond("r", "not_in", ["eu"]), {"r": "ap"}))
        self.assertFalse(self.check(cond("r", "not_in", ["eu"]), {"r": "eu"}))

    def test_membership_value_normalized_to_tuple(self) -> None:
        self.assertEqual(cond("r", "in", ["a", "b"]).value, ("a", "b"))

    def test_ordering_boundaries(self) -> None:
        attrs = {"size": 10}
        self.assertFalse(self.check(cond("size", "lt", 10), attrs))
        self.assertTrue(self.check(cond("size", "le", 10), attrs))
        self.assertFalse(self.check(cond("size", "gt", 10), attrs))
        self.assertTrue(self.check(cond("size", "ge", 10), attrs))
        self.assertTrue(self.check(cond("size", "lt", 10.5), attrs))
        self.assertTrue(self.check(cond("size", "gt", 9.999), attrs))

    def test_ordering_strings(self) -> None:
        self.assertTrue(self.check(cond("v", "lt", "b"), {"v": "a"}))
        self.assertTrue(self.check(cond("v", "ge", "b"), {"v": "b"}))

    def test_ordering_type_mismatch_fails_without_raising(self) -> None:
        self.assertFalse(self.check(cond("size", "lt", 10), {"size": "5"}))
        self.assertFalse(self.check(cond("size", "lt", 10), {"size": True}))
        self.assertFalse(self.check(cond("v", "gt", "a"), {"v": 3}))

    def test_exists(self) -> None:
        self.assertTrue(self.check(cond("owner", "exists", True), {"owner": "x"}))
        self.assertFalse(self.check(cond("owner", "exists", True), {}))
        self.assertTrue(self.check(cond("owner", "exists", False), {}))
        self.assertEqual(cond("owner", "exists", False).check({"owner": "x"}), "owner is present")

    def test_missing_attribute_fails_every_comparison(self) -> None:
        for op, value in (("eq", 1), ("ne", 1), ("in", [1]), ("not_in", [1]), ("lt", 1)):
            with self.subTest(op=op):
                self.assertEqual(cond("x", op, value).check({}), "x is missing")

    def test_failure_reason_names_value_and_condition(self) -> None:
        reason = cond("env", "eq", "prod").check({"env": "dev"})
        self.assertEqual(reason, "env='dev' fails env eq 'prod'")

    def test_rejects_invalid_conditions(self) -> None:
        bad = [
            ("", "eq", 1),
            ("  ", "eq", 1),
            (" env", "eq", 1),
            (5, "eq", 1),
            ("env", "matches", "x"),
            ("env", "eq", None),
            ("env", "eq", ["a"]),
            ("env", "eq", float("nan")),
            ("env", "lt", float("inf")),
            ("env", "lt", True),
            ("env", "lt", None),
            ("env", "in", []),
            ("env", "in", "abc"),
            ("env", "in", [None]),
            ("env", "exists", 1),
            ("env", "exists", "yes"),
        ]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(PolicyError):
                Condition(*args)


class TestRuleAndPolicy(unittest.TestCase):
    def test_rule_normalizes_conditions_to_tuple(self) -> None:
        rule = Rule("r1", ALLOW, [cond("a", "eq", 1)])
        self.assertIsInstance(rule.conditions, tuple)

    def test_rule_rejects_invalid_fields(self) -> None:
        with self.assertRaises(PolicyError):
            Rule("", ALLOW)
        with self.assertRaises(PolicyError):
            Rule("r1", "allow")
        with self.assertRaises(PolicyError):
            Rule("r1", ALLOW, "a eq 1")
        with self.assertRaises(PolicyError):
            Rule("r1", ALLOW, ({"attribute": "a"},))

    def test_policy_rejects_duplicates_and_bad_types(self) -> None:
        with self.assertRaisesRegex(PolicyError, "duplicate rule_id 'r1'"):
            Policy((Rule("r1", ALLOW), Rule("r1", DENY)))
        with self.assertRaises(PolicyError):
            Policy(("r1",))
        with self.assertRaises(PolicyError):
            Policy((), default="deny")
        with self.assertRaises(PolicyError):
            Policy(Rule("r1", ALLOW))

    def test_objects_are_frozen(self) -> None:
        rule = Rule("r1", ALLOW)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.rule_id = "r2"  # type: ignore[misc]


class TestEvaluate(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = Policy(
            (
                Rule("deny-public-secrets", DENY, (
                    cond("visibility", "eq", "public"),
                    cond("classification", "in", ["secret", "restricted"]),
                )),
                Rule("allow-small-prod", ALLOW, (
                    cond("env", "eq", "prod"),
                    cond("size", "le", 100),
                )),
                Rule("allow-owned", ALLOW, (cond("owner", "exists", True),)),
            )
        )

    def test_first_match_wins_and_trace_stops(self) -> None:
        decision = evaluate(
            self.policy,
            {"visibility": "public", "classification": "secret", "env": "prod", "size": 1},
        )
        self.assertEqual(decision.effect, DENY)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.matched_rule, "deny-public-secrets")
        self.assertEqual(
            decision.trace, (RuleTrace("deny-public-secrets", DENY, matched=True),)
        )

    def test_later_rule_matches_with_skipped_reasons_in_order(self) -> None:
        decision = evaluate(self.policy, {"visibility": "private", "env": "prod", "size": 101, "owner": "x"})
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.matched_rule, "allow-owned")
        self.assertEqual(
            [t.rule_id for t in decision.trace],
            ["deny-public-secrets", "allow-small-prod", "allow-owned"],
        )
        self.assertEqual(
            [t.reason for t in decision.trace],
            [
                "visibility='private' fails visibility eq 'public'",
                "size=101 fails size le 100",
                None,
            ],
        )

    def test_boundary_value_matches(self) -> None:
        decision = evaluate(self.policy, {"env": "prod", "size": 100})
        self.assertEqual(decision.matched_rule, "allow-small-prod")

    def test_default_applies_when_nothing_matches(self) -> None:
        decision = evaluate(self.policy, {})
        self.assertEqual(decision.effect, DENY)
        self.assertIsNone(decision.matched_rule)
        self.assertEqual(len(decision.trace), 3)
        self.assertTrue(all(not t.matched for t in decision.trace))

    def test_empty_policy_uses_default(self) -> None:
        for default in Effect:
            with self.subTest(default=default):
                decision = evaluate(Policy(default=default), {"a": 1})
                self.assertEqual(decision, Decision(default, None, ()))

    def test_rule_without_conditions_matches_everything(self) -> None:
        policy = Policy((Rule("catch-all", ALLOW),))
        self.assertEqual(evaluate(policy, {}).matched_rule, "catch-all")

    def test_explain(self) -> None:
        decision = evaluate(self.policy, {"env": "prod", "size": 5})
        self.assertEqual(
            decision.explain(),
            "deny-public-secrets (deny): skipped, visibility is missing\n"
            "allow-small-prod (allow): matched\n"
            "decision: allow by rule allow-small-prod",
        )
        self.assertEqual(evaluate(Policy(), {}).explain(), "no rule matched; default deny")

    def test_deterministic(self) -> None:
        attrs = {"size": 5, "env": "prod"}
        reordered = {"env": "prod", "size": 5}
        self.assertEqual(evaluate(self.policy, attrs), evaluate(self.policy, reordered))

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(PolicyError):
            evaluate([Rule("r", ALLOW)], {})  # type: ignore[arg-type]
        for attrs in ([("a", 1)], {"": 1}, {1: "a"}, {"a": None}, {"a": [1]}, {"a": float("nan")}):
            with self.subTest(attrs=attrs), self.assertRaises(PolicyError):
                evaluate(self.policy, attrs)  # type: ignore[arg-type]


class TestParsing(unittest.TestCase):
    def test_parse_effect(self) -> None:
        self.assertIs(parse_effect("allow"), ALLOW)
        self.assertIs(parse_effect(DENY), DENY)
        for bad in ("ALLOW", "permit", "", None, 1):
            with self.subTest(bad=bad), self.assertRaises(PolicyError):
                parse_effect(bad)

    def test_parse_condition(self) -> None:
        self.assertEqual(
            parse_condition({"attribute": "env", "op": "in", "value": ["a"]}),
            Condition("env", "in", ("a",)),
        )

    def test_parse_rule_defaults_to_no_conditions(self) -> None:
        self.assertEqual(parse_rule({"id": "r1", "effect": "allow"}), Rule("r1", ALLOW))

    def test_parse_policy_round_trip(self) -> None:
        policy = parse_policy(
            [
                {"id": "deny-dev", "effect": "deny", "conditions": [
                    {"attribute": "env", "op": "eq", "value": "dev"},
                ]},
                {"id": "allow-all", "effect": "allow"},
            ],
            default="deny",
        )
        self.assertEqual([r.rule_id for r in policy.rules], ["deny-dev", "allow-all"])
        self.assertEqual(evaluate(policy, {"env": "dev"}).effect, DENY)
        self.assertEqual(evaluate(policy, {"env": "prod"}).effect, ALLOW)

    def test_parse_policy_empty(self) -> None:
        self.assertEqual(parse_policy([]), Policy())

    def test_malformed_records(self) -> None:
        bad_records = [
            "not a mapping",
            {"effect": "allow"},
            {"id": "r1"},
            {"id": "r1", "effect": "allow", "extra": 1},
            {"id": "r1", "effect": "maybe"},
            {"id": "r1", "effect": "allow", "conditions": {"attribute": "a"}},
            {"id": "r1", "effect": "allow", "conditions": [{"attribute": "a", "op": "eq"}]},
            {"id": "r1", "effect": "allow", "conditions": [
                {"attribute": "a", "op": "eq", "value": 1, "note": "x"},
            ]},
            {"id": "r1", "effect": "allow", "conditions": ["a eq 1"]},
        ]
        for record in bad_records:
            with self.subTest(record=record), self.assertRaises(PolicyError):
                parse_policy([record])

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(PolicyError, r"^rule #1: rule is missing keys: effect$"):
            parse_policy([{"id": "ok", "effect": "allow"}, {"id": "bad"}])

    def test_unknown_keys_reported_sorted(self) -> None:
        with self.assertRaisesRegex(PolicyError, "unknown keys: a, z"):
            parse_rule({"id": "r", "effect": "allow", "z": 1, "a": 2})

    def test_parse_policy_rejects_non_iterables(self) -> None:
        for bad in ("rules", {"id": "r"}, 5, None):
            with self.subTest(bad=bad), self.assertRaises(PolicyError):
                parse_policy(bad)  # type: ignore[arg-type]

    def test_parse_policy_rejects_duplicate_ids(self) -> None:
        with self.assertRaises(PolicyError):
            parse_policy([{"id": "r", "effect": "allow"}, {"id": "r", "effect": "deny"}])


if __name__ == "__main__":
    unittest.main()
