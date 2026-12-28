import unittest

from repo_ready.d28c_policy_eval_237 import (
    ALLOW,
    DENY,
    Condition,
    Decision,
    PolicyError,
    Rule,
    RuleTrace,
    evaluate,
    parse_rules,
    validate_attributes,
)


def _table() -> tuple[Rule, ...]:
    return (
        Rule("deny-public-secret", DENY, (
            Condition("visibility", "eq", "public"),
            Condition("classification", "in", ("secret", "restricted")),
        )),
        Rule("allow-owner", ALLOW, (Condition("role", "eq", "owner"),)),
        Rule("allow-small", ALLOW, (Condition("size", "le", 100),)),
    )


class TestEvaluateHappyPaths(unittest.TestCase):
    def test_first_match_wins_and_trace_stops(self) -> None:
        attributes = {"visibility": "public", "classification": "secret", "role": "owner"}
        decision = evaluate(_table(), attributes, default_effect=ALLOW)
        self.assertEqual(decision.effect, DENY)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.matched_rule_id, "deny-public-secret")
        self.assertEqual(len(decision.trace), 1)
        self.assertTrue(decision.trace[0].matched)
        self.assertEqual(
            decision.trace[0].reasons,
            (
                "visibility='public' satisfies eq 'public'",
                "classification='secret' satisfies in ('secret', 'restricted')",
            ),
        )

    def test_trace_lists_skipped_rules_in_order(self) -> None:
        decision = evaluate(_table(), {"visibility": "private", "role": "owner"})
        self.assertEqual(decision.effect, ALLOW)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.matched_rule_id, "allow-owner")
        self.assertEqual(
            decision.trace,
            (
                RuleTrace("deny-public-secret", False, ("visibility='private' fails eq 'public'",)),
                RuleTrace("allow-owner", True, ("role='owner' satisfies eq 'owner'",)),
            ),
        )

    def test_default_effect_when_nothing_matches(self) -> None:
        decision = evaluate(_table(), {"size": 101})
        self.assertEqual(decision.effect, DENY)
        self.assertIsNone(decision.matched_rule_id)
        self.assertEqual([entry.rule_id for entry in decision.trace],
                         ["deny-public-secret", "allow-owner", "allow-small"])
        self.assertTrue(all(not entry.matched for entry in decision.trace))
        self.assertEqual(decision.trace[0].reasons, ("visibility is absent",))

    def test_explain_output(self) -> None:
        decision = evaluate(_table(), {"role": "guest", "size": 5})
        self.assertEqual(
            decision.explain(),
            "deny-public-secret: skipped (visibility is absent)\n"
            "allow-owner: skipped (role='guest' fails eq 'owner')\n"
            "allow-small: matched (size=5 satisfies le 100)\n"
            "decision: allow by allow-small",
        )
        fallback = evaluate((), {}, default_effect=ALLOW)
        self.assertEqual(fallback.explain(), "no rule matched; default allow")

    def test_unconditional_rule_matches_everything(self) -> None:
        decision = evaluate((Rule("catch-all", DENY),), {"anything": 1}, default_effect=ALLOW)
        self.assertEqual(decision, Decision(DENY, "catch-all", (RuleTrace("catch-all", True, ()),)))
        self.assertEqual(decision.trace[0].describe(), "catch-all: matched (no conditions)")

    def test_repeated_evaluation_is_deterministic(self) -> None:
        attributes = {"role": "guest", "size": 7}
        first = evaluate(_table(), attributes)
        self.assertEqual(first, evaluate(_table(), dict(reversed(list(attributes.items())))))

    def test_accepts_list_of_rules(self) -> None:
        decision = evaluate(list(_table()), {"role": "owner"})
        self.assertEqual(decision.matched_rule_id, "allow-owner")


class TestOperators(unittest.TestCase):
    def check(self, condition: Condition, attributes: dict, expected: bool) -> None:
        holds, _ = condition.test(attributes)
        self.assertIs(holds, expected, (condition, attributes))

    def test_eq_and_ne_keep_types_distinct(self) -> None:
        self.check(Condition("n", "eq", 1), {"n": 1.0}, True)
        self.check(Condition("n", "eq", 1), {"n": True}, False)
        self.check(Condition("n", "eq", True), {"n": 1}, False)
        self.check(Condition("n", "eq", "1"), {"n": 1}, False)
        self.check(Condition("n", "ne", "1"), {"n": 1}, True)
        self.check(Condition("n", "ne", 1), {"n": 1}, False)

    def test_membership(self) -> None:
        self.check(Condition("env", "in", ("dev", "qa")), {"env": "qa"}, True)
        self.check(Condition("env", "in", ("dev", "qa")), {"env": "prod"}, False)
        self.check(Condition("env", "not_in", ("dev",)), {"env": "prod"}, True)
        self.check(Condition("env", "not_in", ("dev",)), {"env": "dev"}, False)
        self.check(Condition("flag", "in", (1,)), {"flag": True}, False)

    def test_ordering_boundaries(self) -> None:
        self.check(Condition("n", "lt", 10), {"n": 9.999}, True)
        self.check(Condition("n", "lt", 10), {"n": 10}, False)
        self.check(Condition("n", "le", 10), {"n": 10}, True)
        self.check(Condition("n", "gt", 0), {"n": 0}, False)
        self.check(Condition("n", "gt", 0), {"n": 1}, True)
        self.check(Condition("n", "ge", 0), {"n": 0}, True)
        self.check(Condition("n", "ge", 0), {"n": -1}, False)

    def test_ordering_against_non_numeric_attribute(self) -> None:
        condition = Condition("n", "gt", 0)
        self.assertEqual(condition.test({"n": "5"}), (False, "n='5' is not numeric"))
        self.assertEqual(condition.test({"n": True}), (False, "n=True is not numeric"))

    def test_exists(self) -> None:
        self.assertEqual(Condition("tag", "exists", True).test({"tag": ""}), (True, "tag is present"))
        self.assertEqual(Condition("tag", "exists", True).test({}), (False, "tag is absent"))
        self.assertEqual(Condition("tag", "exists", False).test({}), (True, "tag is absent"))
        self.check(Condition("tag", "exists", False), {"tag": "x"}, False)

    def test_missing_attribute_fails_non_exists_operators(self) -> None:
        self.assertEqual(Condition("x", "ne", "a").test({}), (False, "x is absent"))
        self.check(Condition("x", "not_in", ("a",)), {}, False)


class TestValidation(unittest.TestCase):
    def test_invalid_conditions(self) -> None:
        cases = [
            ("", "eq", 1),
            ("  ", "eq", 1),
            (3, "eq", 1),
            ("a", "like", "x"),
            ("a", ["eq"], "x"),
            ("a", "in", ()),
            ("a", "in", ["x"]),
            ("a", "in", ("x", None)),
            ("a", "lt", "5"),
            ("a", "lt", True),
            ("a", "lt", float("nan")),
            ("a", "exists", 1),
            ("a", "eq", None),
            ("a", "eq", ["x"]),
            ("a", "eq", float("nan")),
        ]
        for attribute, operator, value in cases:
            with self.subTest(attribute=attribute, operator=operator, value=value):
                with self.assertRaises(PolicyError):
                    Condition(attribute, operator, value)

    def test_invalid_rules(self) -> None:
        with self.assertRaisesRegex(PolicyError, "rule_id"):
            Rule("", ALLOW)
        with self.assertRaisesRegex(PolicyError, "effect"):
            Rule("r", "ALLOW")
        with self.assertRaisesRegex(PolicyError, "effect"):
            Rule("r", ["allow"])
        with self.assertRaisesRegex(PolicyError, "tuple"):
            Rule("r", ALLOW, [Condition("a", "eq", 1)])
        with self.assertRaisesRegex(PolicyError, "Condition objects"):
            Rule("r", ALLOW, ({"attribute": "a"},))

    def test_evaluate_rejects_bad_tables(self) -> None:
        with self.assertRaisesRegex(PolicyError, "duplicate rule_id 'r'"):
            evaluate((Rule("r", ALLOW), Rule("r", DENY)), {})
        with self.assertRaises(PolicyError):
            evaluate(("r",), {})
        with self.assertRaises(PolicyError):
            evaluate("rules", {})
        with self.assertRaises(PolicyError):
            evaluate(None, {})

    def test_evaluate_rejects_bad_default(self) -> None:
        with self.assertRaisesRegex(PolicyError, "default_effect"):
            evaluate((), {}, default_effect="maybe")
        with self.assertRaisesRegex(PolicyError, "default_effect"):
            evaluate((), {}, default_effect=[ALLOW])

    def test_invalid_attributes(self) -> None:
        for attributes in ([("a", 1)], {"": 1}, {1: "a"}, {"a": None}, {"a": [1]}, {"a": float("nan")}):
            with self.subTest(attributes=attributes):
                with self.assertRaises(PolicyError):
                    evaluate((), attributes)

    def test_valid_attributes_boundaries(self) -> None:
        validate_attributes({})
        validate_attributes({"a": "", "b": 0, "c": -0.0, "d": False, "e": float("inf")})


class TestParseRules(unittest.TestCase):
    def test_parses_records_in_order(self) -> None:
        rules = parse_rules([
            {"id": "deny-prod", "effect": "deny", "conditions": [
                {"attribute": "env", "operator": "in", "value": ["prod", "staging"]},
                {"attribute": "owner", "operator": "exists"},
            ]},
            {"id": "allow-all", "effect": "allow"},
        ])
        self.assertEqual(
            rules,
            (
                Rule("deny-prod", DENY, (
                    Condition("env", "in", ("prod", "staging")),
                    Condition("owner", "exists", True),
                )),
                Rule("allow-all", ALLOW, ()),
            ),
        )
        self.assertEqual(evaluate(rules, {"env": "prod"}).matched_rule_id, "allow-all")
        self.assertEqual(evaluate(rules, {"env": "prod", "owner": "x"}).effect, DENY)

    def test_empty_records(self) -> None:
        self.assertEqual(parse_rules([]), ())
        self.assertEqual(parse_rules([{"id": "r", "effect": "allow", "conditions": []}]),
                         (Rule("r", ALLOW),))

    def test_malformed_records(self) -> None:
        cases = [
            ("not a list", "sequence"),
            ({"id": "r"}, "sequence"),
            (["r"], "record 0: must be a mapping"),
            ([{"effect": "allow"}], "record 0: missing 'id'"),
            ([{"id": "r"}], "record 0: missing 'effect'"),
            ([{"id": "r", "effect": "allow", "extra": 1}], r"unknown keys \['extra'\]"),
            ([{"id": "r", "effect": "permit"}], "record 0: rule 'r': effect"),
            ([{"id": "r", "effect": "allow", "conditions": "x"}], "conditions must be a list"),
            ([{"id": "r", "effect": "allow", "conditions": ["x"]}],
             "record 0 condition 0: condition must be a mapping"),
            ([{"id": "r", "effect": "allow", "conditions": [{"operator": "eq", "value": 1}]}],
             "missing 'attribute'"),
            ([{"id": "r", "effect": "allow", "conditions": [{"attribute": "a", "value": 1}]}],
             "missing 'operator'"),
            ([{"id": "r", "effect": "allow", "conditions": [{"attribute": "a", "operator": "eq"}]}],
             "missing 'value'"),
            ([{"id": "r", "effect": "allow",
               "conditions": [{"attribute": "a", "operator": "eq", "value": 1, "x": 2}]}],
             r"unknown condition keys \['x'\]"),
            ([{"id": "r", "effect": "allow",
               "conditions": [{"attribute": "a", "operator": "gt", "value": "1"}]}],
             "record 0 condition 0: operator 'gt' requires a numeric value"),
            ([{"id": "r", "effect": "allow",
               "conditions": [{"attribute": "a", "operator": ["in"], "value": [1]}]}],
             "record 0 condition 0: unknown operator"),
            ([{"id": "a", "effect": "allow"}, {"id": "a", "effect": "deny"}],
             "duplicate rule_id 'a'"),
        ]
        for records, message in cases:
            with self.subTest(records=records):
                with self.assertRaisesRegex(PolicyError, message):
                    parse_rules(records)


if __name__ == "__main__":
    unittest.main()
