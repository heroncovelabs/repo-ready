import unittest

from repo_ready.d28c_policy_eval_057 import (
    Condition,
    Decision,
    Effect,
    Operator,
    PolicyError,
    Rule,
    RuleTrace,
    evaluate,
    parse_rules,
    validate_attributes,
)


def _cond(attribute, op, value=None):
    return Condition(attribute, Operator(op), value)


class TestCondition(unittest.TestCase):
    def test_eq_and_ne(self) -> None:
        self.assertEqual(_cond("env", "eq", "prod").check({"env": "prod"}), (True, "env='prod' == 'prod'"))
        self.assertEqual(_cond("env", "eq", "prod").check({"env": "dev"}), (False, "env='dev' != 'prod'"))
        self.assertEqual(_cond("env", "ne", "prod").check({"env": "dev"}), (True, "env='dev' != 'prod'"))
        self.assertEqual(_cond("env", "ne", "prod").check({"env": "prod"}), (False, "env='prod' == 'prod'"))

    def test_equality_is_type_strict(self) -> None:
        self.assertFalse(_cond("n", "eq", 1).check({"n": True})[0])
        self.assertFalse(_cond("flag", "eq", True).check({"flag": 1})[0])
        self.assertFalse(_cond("n", "eq", "1").check({"n": 1})[0])
        self.assertTrue(_cond("n", "eq", 1).check({"n": 1.0})[0])
        self.assertTrue(_cond("flag", "eq", False).check({"flag": False})[0])

    def test_membership(self) -> None:
        member = _cond("env", "in", ("dev", "qa"))
        self.assertEqual(member.check({"env": "qa"}), (True, "env='qa' in ['dev', 'qa']"))
        self.assertEqual(member.check({"env": "prod"}), (False, "env='prod' not in ['dev', 'qa']"))
        excluded = _cond("env", "not_in", ("dev",))
        self.assertTrue(excluded.check({"env": "prod"})[0])
        self.assertFalse(excluded.check({"env": "dev"})[0])

    def test_exists(self) -> None:
        self.assertEqual(_cond("owner", "exists").check({"owner": ""}), (True, "owner is present"))
        self.assertEqual(_cond("owner", "exists").check({}), (False, "owner is absent"))

    def test_absent_attribute_satisfies_only_negative_operators(self) -> None:
        self.assertTrue(_cond("env", "ne", "prod").check({})[0])
        self.assertTrue(_cond("env", "not_in", ("prod",)).check({})[0])
        for op, value in (("eq", "prod"), ("in", ("prod",)), ("lt", 3), ("ge", 0)):
            self.assertEqual(_cond("env", op, value).check({}), (False, "env is absent"))

    def test_ordering_boundaries(self) -> None:
        attrs = {"size": 10}
        self.assertTrue(_cond("size", "le", 10).check(attrs)[0])
        self.assertTrue(_cond("size", "ge", 10).check(attrs)[0])
        self.assertFalse(_cond("size", "lt", 10).check(attrs)[0])
        self.assertFalse(_cond("size", "gt", 10).check(attrs)[0])
        self.assertEqual(_cond("size", "lt", 10.5).check(attrs), (True, "size=10 < 10.5"))
        self.assertEqual(_cond("size", "gt", 10).check(attrs), (False, "size=10 not > 10"))
        self.assertTrue(_cond("size", "lt", float("inf")).check(attrs)[0])

    def test_ordering_on_non_numeric_attribute_fails(self) -> None:
        self.assertEqual(_cond("size", "lt", 5).check({"size": "3"}), (False, "size='3' is not numeric"))
        self.assertEqual(_cond("size", "lt", 5).check({"size": True}), (False, "size=True is not numeric"))

    def test_invalid_conditions(self) -> None:
        bad = [
            lambda: Condition("", Operator.EQ, "x"),
            lambda: Condition("   ", Operator.EQ, "x"),
            lambda: Condition(3, Operator.EQ, "x"),
            lambda: Condition("a", "eq", "x"),
            lambda: Condition("a", Operator.EXISTS, "x"),
            lambda: Condition("a", Operator.EQ),
            lambda: Condition("a", Operator.EQ, ["x"]),
            lambda: Condition("a", Operator.EQ, float("nan")),
            lambda: Condition("a", Operator.IN, ()),
            lambda: Condition("a", Operator.IN, ["x"]),
            lambda: Condition("a", Operator.IN, ("x", None)),
            lambda: Condition("a", Operator.LT, "5"),
            lambda: Condition("a", Operator.GT, True),
        ]
        for factory in bad:
            with self.assertRaises(PolicyError):
                factory()


class TestRule(unittest.TestCase):
    def test_invalid_rules(self) -> None:
        with self.assertRaises(PolicyError):
            Rule("", Effect.ALLOW)
        with self.assertRaises(PolicyError):
            Rule("r", "allow")
        with self.assertRaises(PolicyError):
            Rule("r", Effect.ALLOW, [_cond("a", "exists")])
        with self.assertRaises(PolicyError):
            Rule("r", Effect.ALLOW, ("not a condition",))


class TestEvaluate(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = (
            Rule("deny-public-secrets", Effect.DENY, (
                _cond("visibility", "eq", "public"),
                _cond("classification", "in", ("secret", "restricted")),
            )),
            Rule("allow-owner", Effect.ALLOW, (_cond("owner", "eq", "alice"),)),
            Rule("allow-small-internal", Effect.ALLOW, (
                _cond("visibility", "eq", "internal"),
                _cond("size_mb", "le", 100),
            )),
        )

    def test_first_match_wins_and_trace_stops(self) -> None:
        decision = evaluate(self.rules, {"visibility": "internal", "owner": "alice", "size_mb": 5})
        self.assertEqual(decision.effect, Effect.ALLOW)
        self.assertEqual(decision.rule_id, "allow-owner")
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.trace, (
            RuleTrace("deny-public-secrets", False, "visibility='internal' != 'public'"),
            RuleTrace("allow-owner", True, "owner='alice' == 'alice'"),
        ))

    def test_deny_rule_takes_precedence_by_order(self) -> None:
        decision = evaluate(
            self.rules, {"visibility": "public", "classification": "secret", "owner": "alice"}
        )
        self.assertEqual(decision.effect, Effect.DENY)
        self.assertEqual(decision.rule_id, "deny-public-secrets")
        self.assertFalse(decision.allowed)
        self.assertEqual(
            decision.trace[0].reason,
            "visibility='public' == 'public'; classification='secret' in ['secret', 'restricted']",
        )

    def test_reason_reports_first_failing_condition(self) -> None:
        decision = evaluate(self.rules, {"visibility": "internal", "size_mb": 101})
        self.assertEqual(decision.trace[-1], RuleTrace("allow-small-internal", False, "size_mb=101 not <= 100"))

    def test_no_match_falls_back_to_default(self) -> None:
        attrs = {"visibility": "internal", "size_mb": 500}
        decision = evaluate(self.rules, attrs)
        self.assertEqual(decision.effect, Effect.DENY)
        self.assertIsNone(decision.rule_id)
        self.assertEqual([t.rule_id for t in decision.trace], [r.rule_id for r in self.rules])
        self.assertEqual(evaluate(self.rules, attrs, default=Effect.ALLOW).effect, Effect.ALLOW)

    def test_empty_inputs(self) -> None:
        self.assertEqual(evaluate([], {}), Decision(Effect.DENY, None, ()))
        self.assertEqual(evaluate((), {}, default=Effect.ALLOW), Decision(Effect.ALLOW, None, ()))
        decision = evaluate(self.rules, {})
        self.assertEqual(decision.rule_id, None)
        self.assertEqual(decision.trace[0].reason, "visibility is absent")

    def test_rule_without_conditions_matches_all(self) -> None:
        rules = [Rule("catch-all", Effect.ALLOW), Rule("never", Effect.DENY)]
        decision = evaluate(rules, {})
        self.assertEqual(decision.rule_id, "catch-all")
        self.assertEqual(decision.trace, (RuleTrace("catch-all", True, "no conditions (matches all)"),))

    def test_deterministic_output(self) -> None:
        attrs = {"size_mb": 1, "visibility": "internal"}
        first = evaluate(self.rules, attrs)
        reordered = evaluate(self.rules, dict(reversed(list(attrs.items()))))
        self.assertEqual(first, reordered)
        self.assertEqual(first.explain(), reordered.explain())

    def test_explain(self) -> None:
        decision = evaluate(self.rules, {"visibility": "internal", "size_mb": 1})
        self.assertEqual(decision.explain(), "\n".join([
            "skip  deny-public-secrets: visibility='internal' != 'public'",
            "skip  allow-owner: owner is absent",
            "MATCH allow-small-internal: visibility='internal' == 'internal'; size_mb=1 <= 100",
            "=> allow (rule allow-small-internal)",
        ]))
        self.assertEqual(evaluate([], {}).explain(), "=> deny (default)")

    def test_invalid_evaluate_inputs(self) -> None:
        with self.assertRaisesRegex(PolicyError, "duplicate rule id 'a'"):
            evaluate([Rule("a", Effect.ALLOW), Rule("a", Effect.DENY)], {})
        with self.assertRaisesRegex(PolicyError, r"rules\[0\]"):
            evaluate([{"id": "a"}], {})
        with self.assertRaises(PolicyError):
            evaluate("rules", {})
        with self.assertRaises(PolicyError):
            evaluate(None, {})
        with self.assertRaises(PolicyError):
            evaluate([], [("a", 1)])
        with self.assertRaises(PolicyError):
            evaluate([], {}, default="allow")


class TestValidateAttributes(unittest.TestCase):
    def test_returns_plain_copy(self) -> None:
        source = {"a": 1, "b": "x", "c": True, "d": 1.5}
        checked = validate_attributes(source)
        self.assertEqual(checked, source)
        self.assertIsNot(checked, source)

    def test_rejects_malformed(self) -> None:
        for attrs in ({"": 1}, {1: 1}, {"a": None}, {"a": [1]}, {"a": float("nan")}, "a=1"):
            with self.assertRaises(PolicyError):
                validate_attributes(attrs)


class TestParseRules(unittest.TestCase):
    def test_parses_records(self) -> None:
        rules = parse_rules([
            {"id": "r1", "effect": "deny", "when": [
                {"attribute": "env", "op": "in", "value": ["prod", "staging"]},
                {"attribute": "owner", "op": "exists"},
            ]},
            {"id": "r2", "effect": "allow"},
        ])
        self.assertEqual(rules, (
            Rule("r1", Effect.DENY, (
                Condition("env", Operator.IN, ("prod", "staging")),
                Condition("owner", Operator.EXISTS),
            )),
            Rule("r2", Effect.ALLOW),
        ))
        self.assertEqual(evaluate(rules, {"env": "prod", "owner": "bob"}).rule_id, "r1")

    def test_empty_records(self) -> None:
        self.assertEqual(parse_rules([]), ())

    def test_malformed_records(self) -> None:
        cases = [
            ([["id", "r"]], r"records\[0\]: expected a mapping"),
            ([{"effect": "allow"}], r"records\[0\]: 'id' and 'effect' are required"),
            ([{"id": "r", "effect": "permit"}], "unknown effect 'permit'"),
            ([{"id": "r", "effect": ["allow"]}], "unknown effect"),
            ([{"id": "r", "effect": "allow", "extra": 1}], r"unknown keys \['extra'\]"),
            ([{"id": "", "effect": "allow"}], r"records\[0\]: rule id"),
            ([{"id": "r", "effect": "allow", "when": "env=prod"}], "'when' must be a list"),
            ([{"id": "r", "effect": "allow", "when": [1]}], r"when\[0\]: expected a mapping"),
            ([{"id": "r", "effect": "allow", "when": [{"op": "eq"}]}], "'attribute' and 'op' are required"),
            ([{"id": "r", "effect": "allow", "when": [{"attribute": "a", "op": "like"}]}], "unknown operator"),
            ([{"id": "r", "effect": "allow", "when": [{"attribute": "a", "op": "lt", "value": "x"}]}],
             r"records\[0\]\.when\[0\]: condition 'lt' needs a numeric value"),
            ([{"id": "r", "effect": "allow", "when": [{"attribute": "a", "op": "eq", "value": 1, "x": 2}]}],
             "unknown keys"),
            ([{"id": "r", "effect": "allow"}, {"id": "r", "effect": "deny"}], r"records\[1\]: duplicate rule id"),
        ]
        for records, pattern in cases:
            with self.subTest(records=records):
                with self.assertRaisesRegex(PolicyError, pattern):
                    parse_rules(records)

    def test_rejects_non_iterable_containers(self) -> None:
        for records in ("rules", {"id": "r", "effect": "allow"}, 42, None):
            with self.assertRaises(PolicyError):
                parse_rules(records)


if __name__ == "__main__":
    unittest.main()
