import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_policy_eval_137 import (
    ALLOW,
    DENY,
    Condition,
    Decision,
    PolicyError,
    PolicyTable,
    Rule,
    TraceStep,
    evaluate,
    parse_table,
)

RECORDS = [
    {
        "id": "deny-archived",
        "effect": "deny",
        "conditions": [{"attribute": "archived", "operator": "eq", "value": True}],
    },
    {
        "id": "allow-public-docs",
        "effect": "allow",
        "conditions": [
            {"attribute": "visibility", "operator": "eq", "value": "public"},
            {"attribute": "path", "operator": "prefix", "value": "docs/"},
        ],
    },
    {
        "id": "allow-small-team",
        "effect": "allow",
        "conditions": [
            {"attribute": "team", "operator": "in", "value": ["core", "infra"]},
            {"attribute": "size", "operator": "le", "value": 100},
        ],
    },
]


class EvaluateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.table = parse_table(RECORDS)

    def test_first_match_wins_and_stops(self) -> None:
        decision = evaluate(
            self.table,
            {"archived": True, "visibility": "public", "path": "docs/a.md"},
        )
        self.assertEqual(decision.effect, DENY)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.matched_rule_id, "deny-archived")
        self.assertEqual(len(decision.trace), 1)
        self.assertTrue(decision.trace[0].matched)

    def test_trace_lists_skipped_rules_in_order(self) -> None:
        decision = evaluate(
            self.table,
            {"archived": False, "visibility": "public", "path": "docs/a.md"},
        )
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.matched_rule_id, "allow-public-docs")
        self.assertEqual(
            decision.trace,
            (
                TraceStep(0, "deny-archived", DENY, False, "archived=False eq True fails"),
                TraceStep(
                    1,
                    "allow-public-docs",
                    ALLOW,
                    True,
                    "visibility='public' eq 'public' holds; "
                    "path='docs/a.md' prefix 'docs/' holds",
                ),
            ),
        )

    def test_default_effect_when_nothing_matches(self) -> None:
        decision = evaluate(self.table, {"team": "core", "size": 101})
        self.assertEqual(decision.effect, DENY)
        self.assertIsNone(decision.matched_rule_id)
        self.assertEqual([step.rule_id for step in decision.trace], [r["id"] for r in RECORDS])
        self.assertEqual(decision.trace[2].reason, "size=101 le 100 fails")

    def test_boundary_value_is_inclusive_for_le(self) -> None:
        decision = evaluate(self.table, {"team": "infra", "size": 100})
        self.assertEqual(decision.matched_rule_id, "allow-small-team")

    def test_empty_table_uses_default(self) -> None:
        self.assertEqual(evaluate(PolicyTable(), {}), Decision(DENY, None, ()))
        allow_all = PolicyTable(default_effect=ALLOW)
        self.assertTrue(evaluate(allow_all, {"x": 1}).allowed)

    def test_rule_without_conditions_matches_everything(self) -> None:
        table = PolicyTable((Rule("catch-all", ALLOW),))
        decision = evaluate(table, {})
        self.assertEqual(decision.matched_rule_id, "catch-all")
        self.assertEqual(decision.trace[0].reason, "no conditions")

    def test_explain_is_deterministic(self) -> None:
        attributes = {"team": "ops"}
        first = evaluate(self.table, attributes).explain()
        self.assertEqual(first, evaluate(self.table, dict(attributes)).explain())
        self.assertEqual(
            first.splitlines(),
            [
                "#0 deny-archived (deny) skipped: archived is not present",
                "#1 allow-public-docs (allow) skipped: visibility is not present",
                "#2 allow-small-team (allow) skipped: team='ops' in ('core', 'infra') fails",
                "no rule matched; default deny",
            ],
        )

    def test_explain_names_matching_rule(self) -> None:
        decision = evaluate(PolicyTable((Rule("r", ALLOW),)), {})
        self.assertEqual(decision.explain().splitlines()[-1], "decision allow by rule r")

    def test_input_attributes_are_not_modified(self) -> None:
        attributes = {"archived": True}
        evaluate(self.table, attributes)
        self.assertEqual(attributes, {"archived": True})


class OperatorTest(unittest.TestCase):
    def check(self, condition: Condition, attributes: dict) -> bool:
        return condition.check(attributes)[0]

    def test_equality_keeps_bool_distinct_from_numbers(self) -> None:
        self.assertFalse(self.check(Condition("flag", "eq", 1), {"flag": True}))
        self.assertTrue(self.check(Condition("flag", "ne", 0), {"flag": False}))
        self.assertTrue(self.check(Condition("n", "eq", 1), {"n": 1.0}))
        self.assertFalse(self.check(Condition("n", "in", (True,)), {"n": 1}))

    def test_set_operators(self) -> None:
        self.assertTrue(self.check(Condition("t", "in", ("a", "b")), {"t": "b"}))
        self.assertTrue(self.check(Condition("t", "not_in", ("a",)), {"t": "b"}))
        self.assertFalse(self.check(Condition("t", "not_in", ("a",)), {"t": "a"}))

    def test_ordering_operators_at_boundaries(self) -> None:
        cases = [("lt", 5, False), ("le", 5, True), ("gt", 5, False), ("ge", 5, True),
                 ("lt", 4.5, True), ("gt", 5.5, True)]
        for operator, actual, expected in cases:
            with self.subTest(operator=operator, actual=actual):
                self.assertEqual(self.check(Condition("n", operator, 5), {"n": actual}), expected)

    def test_ordering_rejects_non_numeric_attribute(self) -> None:
        condition = Condition("n", "gt", 0)
        self.assertEqual(condition.check({"n": "9"}), (False, "n='9' is not a number"))
        self.assertFalse(self.check(condition, {"n": True}))

    def test_prefix_requires_string_attribute(self) -> None:
        condition = Condition("p", "prefix", "src/")
        self.assertTrue(self.check(condition, {"p": "src/x.py"}))
        self.assertEqual(condition.check({"p": 3}), (False, "p=3 is not a string"))
        self.assertTrue(self.check(Condition("p", "prefix", ""), {"p": ""}))

    def test_presence_operators(self) -> None:
        self.assertTrue(self.check(Condition("a", "exists"), {"a": ""}))
        self.assertFalse(self.check(Condition("a", "exists"), {}))
        self.assertTrue(self.check(Condition("a", "missing"), {}))
        self.assertFalse(self.check(Condition("a", "missing"), {"a": 0}))

    def test_missing_attribute_fails_value_operators(self) -> None:
        self.assertEqual(Condition("a", "ne", "x").check({}), (False, "a is not present"))


class ValidationTest(unittest.TestCase):
    def test_condition_rejects_bad_values(self) -> None:
        cases = [
            ("", "eq", 1),
            (" a", "eq", 1),
            ("a", "regex", "x"),
            ("a", "exists", 1),
            ("a", "in", ()),
            ("a", "in", "abc"),
            ("a", "in", ([1],)),
            ("a", "lt", "5"),
            ("a", "ge", True),
            ("a", "prefix", 1),
            ("a", "eq", None),
            ("a", "eq", [1]),
        ]
        for attribute, operator, value in cases:
            with self.subTest(operator=operator, value=value):
                with self.assertRaises(PolicyError):
                    Condition(attribute, operator, value)

    def test_condition_normalizes_list_values(self) -> None:
        self.assertEqual(Condition("a", "in", ["x", "y"]).value, ("x", "y"))

    def test_rule_and_table_validation(self) -> None:
        with self.assertRaises(PolicyError):
            Rule("", ALLOW)
        with self.assertRaises(PolicyError):
            Rule("r", "permit")
        with self.assertRaises(PolicyError):
            Rule("r", ALLOW, ("not a condition",))
        with self.assertRaises(PolicyError):
            PolicyTable((Rule("r", ALLOW), Rule("r", DENY)))
        with self.assertRaises(PolicyError):
            PolicyTable(("rule",))
        with self.assertRaises(PolicyError):
            PolicyTable(default_effect="maybe")

    def test_dataclasses_are_frozen(self) -> None:
        rule = Rule("r", ALLOW)
        with self.assertRaises(FrozenInstanceError):
            rule.effect = DENY  # type: ignore[misc]

    def test_evaluate_rejects_bad_arguments(self) -> None:
        table = PolicyTable()
        with self.assertRaises(PolicyError):
            evaluate([], {})  # type: ignore[arg-type]
        for attributes in ([("a", 1)], {"": 1}, {1: 1}, {"a": None}, {"a": [1]}):
            with self.subTest(attributes=attributes):
                with self.assertRaises(PolicyError):
                    evaluate(table, attributes)  # type: ignore[arg-type]


class ParseTableTest(unittest.TestCase):
    def test_parse_preserves_order_and_default(self) -> None:
        table = parse_table(RECORDS, default_effect=ALLOW)
        self.assertEqual([rule.rule_id for rule in table.rules], [r["id"] for r in RECORDS])
        self.assertEqual(table.default_effect, ALLOW)
        self.assertEqual(table.rules[2].conditions[0].value, ("core", "infra"))

    def test_parse_empty_records(self) -> None:
        self.assertEqual(parse_table([]), PolicyTable())

    def test_conditions_are_optional(self) -> None:
        table = parse_table([{"id": "all", "effect": "allow"}])
        self.assertEqual(table.rules, (Rule("all", ALLOW),))

    def test_malformed_records_report_location(self) -> None:
        cases = [
            ("rules", "records must be a list"),
            ({"id": "r"}, "records must be a list"),
            (["r"], r"rule\[0\]: rule must be a mapping"),
            ([{"effect": "allow"}], r"rule\[0\]: rule is missing 'id'"),
            ([{"id": "r"}], r"rule\[0\]: rule is missing 'effect'"),
            ([{"id": "r", "effect": "allow", "extra": 1}], r"unknown rule keys \['extra'\]"),
            ([{"id": "r", "effect": "nope"}], r"rule\[0\]: effect must be one of"),
            ([{"id": "r", "effect": "allow", "conditions": "x"}], "conditions must be a list"),
            (
                [{"id": "r", "effect": "allow", "conditions": [1]}],
                r"rule\[0\]\.conditions\[0\]: condition must be a mapping",
            ),
            (
                [{"id": "r", "effect": "allow", "conditions": [{"operator": "eq"}]}],
                r"condition is missing 'attribute'",
            ),
            (
                [{"id": "r", "effect": "allow", "conditions": [{"attribute": "a"}]}],
                r"condition is missing 'operator'",
            ),
            (
                [{"id": "r", "effect": "allow",
                  "conditions": [{"attribute": "a", "operator": "eq", "value": 1, "x": 2}]}],
                r"unknown condition keys \['x'\]",
            ),
            (
                [{"id": "r", "effect": "allow",
                  "conditions": [{"attribute": "a", "operator": "lt", "value": "z"}]}],
                r"rule\[0\]\.conditions\[0\]: operator 'lt' needs a numeric value",
            ),
            (
                [{"id": "r", "effect": "allow"}, {"id": "r", "effect": "deny"}],
                "duplicate rule_id 'r'",
            ),
        ]
        for records, message in cases:
            with self.subTest(records=records):
                with self.assertRaisesRegex(PolicyError, message):
                    parse_table(records)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
