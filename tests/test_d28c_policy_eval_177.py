from __future__ import annotations

import pytest

from repo_ready.d28c_policy_eval_177 import (
    ALLOW,
    DENY,
    Condition,
    Decision,
    Rule,
    TraceEntry,
    evaluate,
    explain,
    parse_rules,
)

RECORDS = [
    {
        "id": "deny-public-secrets",
        "effect": "deny",
        "conditions": [
            {"attribute": "visibility", "operator": "eq", "value": "public"},
            {"attribute": "classification", "operator": "in", "value": ["secret", "restricted"]},
        ],
    },
    {
        "id": "allow-small-prod",
        "effect": "allow",
        "conditions": [
            {"attribute": "env", "operator": "eq", "value": "prod"},
            {"attribute": "size", "operator": "le", "value": 100},
        ],
    },
    {"id": "deny-rest", "effect": "deny"},
]


def table() -> tuple[Rule, ...]:
    return parse_rules(RECORDS)


# --- happy paths -----------------------------------------------------------


def test_parse_rules_preserves_order_and_shape() -> None:
    rules = table()
    assert [rule.rule_id for rule in rules] == ["deny-public-secrets", "allow-small-prod", "deny-rest"]
    assert rules[0].conditions[1] == Condition("classification", "in", ("secret", "restricted"))
    assert rules[2].conditions == ()


def test_first_match_wins_and_trace_stops_there() -> None:
    decision = evaluate(table(), {"env": "prod", "size": 10, "visibility": "private"})
    assert decision.effect == ALLOW
    assert decision.allowed
    assert decision.matched_rule_id == "allow-small-prod"
    assert [entry.rule_id for entry in decision.trace] == ["deny-public-secrets", "allow-small-prod"]
    assert decision.trace[0] == TraceEntry(
        "deny-public-secrets", False, "failed visibility eq 'public' (actual 'private')"
    )
    assert decision.trace[1] == TraceEntry(
        "allow-small-prod", True, "matched env eq 'prod'; size le 100"
    )


def test_earlier_deny_overrides_later_allow() -> None:
    attributes = {"env": "prod", "size": 1, "visibility": "public", "classification": "secret"}
    decision = evaluate(table(), attributes)
    assert decision.effect == DENY
    assert not decision.allowed
    assert decision.matched_rule_id == "deny-public-secrets"
    assert len(decision.trace) == 1


def test_catch_all_rule_matches_anything() -> None:
    decision = evaluate(table(), {"env": "dev", "visibility": "private"})
    assert decision.matched_rule_id == "deny-rest"
    assert decision.trace[-1] == TraceEntry("deny-rest", True, "no conditions; matches any resource")


def test_explain_renders_trace() -> None:
    decision = evaluate(table(), {"env": "prod", "size": 10, "visibility": "private"})
    assert explain(decision) == (
        "decision: allow (rule 'allow-small-prod')\n"
        "  1. deny-public-secrets: skip - failed visibility eq 'public' (actual 'private')\n"
        "  2. allow-small-prod: match - matched env eq 'prod'; size le 100"
    )


def test_explain_default_decision() -> None:
    decision = evaluate([], {})
    assert explain(decision) == "decision: deny (default; no rule matched)"


@pytest.mark.parametrize(
    ("operator", "value", "actual", "expected"),
    [
        ("eq", "a", "a", True),
        ("eq", "a", "b", False),
        ("ne", "a", "b", True),
        ("ne", "a", "a", False),
        ("lt", 5, 4, True),
        ("lt", 5, 5, False),
        ("le", 5, 5, True),
        ("le", 5, 6, False),
        ("gt", 5, 6, True),
        ("gt", 5, 5, False),
        ("ge", 5, 5, True),
        ("ge", 5, 4.999, False),
        ("in", ("a", "b"), "b", True),
        ("in", ("a", "b"), "c", False),
        ("not_in", ("a", "b"), "c", True),
        ("not_in", ("a", "b"), "a", False),
        ("exists", None, "", True),
    ],
)
def test_operators_and_boundaries(operator: str, value: object, actual: object, expected: bool) -> None:
    assert Condition("x", operator, value).holds({"x": actual}) is expected


def test_int_and_float_compare_numerically() -> None:
    assert Condition("x", "eq", 1).holds({"x": 1.0})
    assert Condition("x", "ge", 0.5).holds({"x": 1})


def test_bool_never_equals_number() -> None:
    assert not Condition("x", "eq", 1).holds({"x": True})
    assert not Condition("x", "in", (0, 1)).holds({"x": False})
    assert Condition("x", "eq", True).holds({"x": True})
    assert Condition("x", "ne", 1).holds({"x": True})


def test_ordering_on_non_numeric_attribute_does_not_match() -> None:
    assert not Condition("x", "gt", 1).holds({"x": "2"})
    assert not Condition("x", "gt", 0).holds({"x": True})


# --- edge cases ------------------------------------------------------------


def test_empty_table_uses_default() -> None:
    assert evaluate([], {"env": "prod"}) == Decision(DENY, None, ())
    assert evaluate((), {}, default=ALLOW) == Decision(ALLOW, None, ())


def test_empty_records_parse_to_empty_table() -> None:
    assert parse_rules([]) == ()


def test_no_match_falls_back_to_default_with_full_trace() -> None:
    rules = table()[:2]
    decision = evaluate(rules, {}, default=ALLOW)
    assert decision.effect == ALLOW
    assert decision.matched_rule_id is None
    assert [entry.matched for entry in decision.trace] == [False, False]
    assert decision.trace[0].reason == "attribute 'visibility' is missing"
    assert decision.trace[1].reason == "attribute 'env' is missing"


def test_missing_attribute_fails_negative_operators() -> None:
    assert not Condition("x", "ne", "a").holds({})
    assert not Condition("x", "not_in", ("a",)).holds({})
    assert not Condition("x", "exists").holds({})


def test_reason_reports_first_failing_condition_only() -> None:
    decision = evaluate(table(), {"env": "prod", "size": 101})
    entry = decision.trace[1]
    assert entry.reason == "failed size le 100 (actual 101)"


def test_evaluation_is_deterministic() -> None:
    attributes = {"env": "prod", "size": 100, "visibility": "private"}
    first = evaluate(table(), attributes)
    assert all(evaluate(table(), attributes) == first for _ in range(5))
    assert explain(first) == explain(evaluate(table(), dict(reversed(list(attributes.items())))))


def test_condition_describe() -> None:
    assert Condition("x", "exists").describe() == "x exists"
    assert Condition("x", "in", ("a", 1)).describe() == "x in ['a', 1]"


# --- invalid input ---------------------------------------------------------


@pytest.mark.parametrize(
    ("records", "error", "message"),
    [
        ("rules", TypeError, "sequence of mappings"),
        ({"id": "a"}, TypeError, "sequence of mappings"),
        ([42], TypeError, "rule record 0 must be a mapping"),
        ([{"effect": "allow"}], ValueError, "missing 'id'"),
        ([{"id": "a"}], ValueError, "missing 'effect'"),
        ([{"id": "a", "effect": "allow", "extra": 1}], ValueError, "unknown keys: extra"),
        ([{"id": "a", "effect": "permit"}], ValueError, "effect must be"),
        ([{"id": "", "effect": "allow"}], ValueError, "non-empty"),
        ([{"id": 7, "effect": "allow"}], TypeError, "rule id must be a string"),
        ([{"id": "a", "effect": "allow"}, {"id": "a", "effect": "deny"}], ValueError, "duplicate rule id"),
        ([{"id": "a", "effect": "allow", "conditions": "env"}], TypeError, "conditions must be a list"),
        ([{"id": "a", "effect": "allow", "conditions": ["env"]}], TypeError, "condition 0 must be a mapping"),
        (
            [{"id": "a", "effect": "allow", "conditions": [{"operator": "eq", "value": 1}]}],
            ValueError,
            "missing 'attribute'",
        ),
        (
            [{"id": "a", "effect": "allow", "conditions": [{"attribute": "x", "value": 1}]}],
            ValueError,
            "missing 'operator'",
        ),
        (
            [{"id": "a", "effect": "allow", "conditions": [{"attribute": "x", "operator": "eq", "v": 1}]}],
            ValueError,
            "unknown keys: v",
        ),
    ],
)
def test_parse_rules_rejects_malformed_records(records: object, error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        parse_rules(records)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("attribute", "operator", "value", "error", "message"),
    [
        ("x", "matches", "a", ValueError, "unknown operator"),
        (" ", "eq", "a", ValueError, "non-empty"),
        ("x", "exists", "a", ValueError, "takes no value"),
        ("x", "in", "a", TypeError, "requires a tuple"),
        ("x", "in", (), ValueError, "at least one value"),
        ("x", "in", (["a"],), TypeError, "must be a str"),
        ("x", "lt", "5", TypeError, "numeric value"),
        ("x", "lt", True, TypeError, "numeric value"),
        ("x", "gt", float("inf"), ValueError, "finite"),
        ("x", "eq", float("nan"), ValueError, "finite"),
        ("x", "eq", None, TypeError, "must be a str"),
        ("x", "eq", ("a",), TypeError, "must be a str"),
    ],
)
def test_condition_rejects_invalid_values(
    attribute: str, operator: str, value: object, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        Condition(attribute, operator, value)  # type: ignore[arg-type]


def test_rule_rejects_bad_conditions() -> None:
    with pytest.raises(TypeError, match="must be a tuple"):
        Rule("a", ALLOW, [Condition("x", "exists")])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Condition objects"):
        Rule("a", ALLOW, ({"attribute": "x"},))  # type: ignore[arg-type]


def test_parse_rules_rejects_list_value_for_scalar_operator() -> None:
    record = {"id": "a", "effect": "allow", "conditions": [{"attribute": "x", "operator": "eq", "value": [1]}]}
    with pytest.raises(TypeError, match="must be a str"):
        parse_rules([record])


@pytest.mark.parametrize(
    ("attributes", "error", "message"),
    [
        ([("x", 1)], TypeError, "attributes must be a mapping"),
        ({"": 1}, ValueError, "non-empty"),
        ({1: "a"}, TypeError, "attribute name must be a string"),
        ({"x": None}, TypeError, "attribute 'x'"),
        ({"x": [1]}, TypeError, "attribute 'x'"),
        ({"x": float("nan")}, ValueError, "finite"),
    ],
)
def test_evaluate_rejects_malformed_attributes(attributes: object, error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        evaluate(table(), attributes)  # type: ignore[arg-type]


def test_evaluate_validates_attributes_even_for_empty_table() -> None:
    with pytest.raises(TypeError):
        evaluate([], {"x": object()})  # type: ignore[dict-item]


def test_evaluate_rejects_bad_rules_and_default() -> None:
    with pytest.raises(ValueError, match="default must be"):
        evaluate([], {}, default="maybe")
    with pytest.raises(TypeError, match="sequence of Rule"):
        evaluate("rules", {})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="sequence of Rule"):
        evaluate([{"id": "a", "effect": "allow"}], {})  # type: ignore[list-item]


def test_explain_rejects_non_decision() -> None:
    with pytest.raises(TypeError, match="must be a Decision"):
        explain("allow")  # type: ignore[arg-type]
