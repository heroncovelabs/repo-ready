from __future__ import annotations

import pytest

from repo_ready.d28c_policy_eval_077 import (
    ALLOW,
    DENY,
    Condition,
    Decision,
    PolicyEvalError,
    Rule,
    TraceStep,
    evaluate,
    explain,
    parse_rules,
)


def _prod_allow() -> Rule:
    return Rule("allow-prod", ALLOW, (Condition("env", "eq", "prod"),))


def test_first_match_wins_over_later_rules() -> None:
    rules = [
        Rule("deny-all", DENY),
        Rule("allow-prod", ALLOW, (Condition("env", "eq", "prod"),)),
    ]
    decision = evaluate(rules, {"env": "prod"})
    assert decision.effect == DENY
    assert decision.rule_id == "deny-all"
    assert decision.used_default is False


def test_later_rule_applies_when_earlier_does_not_match() -> None:
    rules = [Rule("deny-dev", DENY, (Condition("env", "eq", "dev"),)), _prod_allow()]
    decision = evaluate(rules, {"env": "prod"})
    assert decision.effect == ALLOW
    assert decision.rule_id == "allow-prod"


def test_default_used_when_no_rule_matches() -> None:
    decision = evaluate([_prod_allow()], {"env": "dev"})
    assert decision.effect == DENY
    assert decision.rule_id is None
    assert decision.used_default is True


def test_default_can_be_allow() -> None:
    decision = evaluate([_prod_allow()], {"env": "dev"}, default=ALLOW)
    assert decision.effect == ALLOW
    assert decision.used_default is True


def test_empty_rules_yield_default_with_empty_trace() -> None:
    decision = evaluate([], {"env": "prod"})
    assert decision == Decision(DENY, None, ())


def test_empty_attributes_with_catch_all_rule() -> None:
    decision = evaluate([Rule("any", ALLOW)], {})
    assert decision.effect == ALLOW
    assert decision.trace == (TraceStep("any", ALLOW, True, ()),)


def test_empty_attributes_with_conditioned_rule_does_not_match() -> None:
    decision = evaluate([_prod_allow()], {})
    assert decision.used_default is True
    assert decision.trace[0].matched is False
    assert decision.trace[0].reasons == ("env missing -> no match",)


def test_conditions_are_conjunctive() -> None:
    rule = Rule(
        "r",
        ALLOW,
        (Condition("env", "eq", "prod"), Condition("tier", "eq", "gold")),
    )
    assert evaluate([rule], {"env": "prod", "tier": "gold"}).effect == ALLOW
    partial = evaluate([rule], {"env": "prod", "tier": "silver"})
    assert partial.used_default is True
    assert [r.endswith("no match") for r in partial.trace[0].reasons] == [False, True]


def test_trace_contains_only_examined_rules_in_order() -> None:
    rules = [
        Rule("a", DENY, (Condition("x", "eq", 1),)),
        Rule("b", ALLOW, (Condition("x", "eq", 2),)),
        Rule("c", ALLOW, (Condition("x", "eq", 3),)),
        Rule("d", DENY),
    ]
    decision = evaluate(rules, {"x": 2})
    assert [step.rule_id for step in decision.trace] == ["a", "b"]
    assert [step.matched for step in decision.trace] == [False, True]
    assert decision.rule_id == "b"


def test_trace_steps_record_effect_and_reasons() -> None:
    decision = evaluate([_prod_allow()], {"env": "prod"})
    step = decision.trace[0]
    assert step.effect == ALLOW
    assert step.matched is True
    assert step.reasons == ("env='prod' eq 'prod' -> match",)


def test_in_and_not_in_operators() -> None:
    rules = [
        Rule("in-list", ALLOW, (Condition("region", "in", ("eu", "us")),)),
        Rule("not-in", DENY, (Condition("region", "not_in", frozenset({"cn"})),)),
    ]
    assert evaluate(rules, {"region": "us"}).rule_id == "in-list"
    assert evaluate(rules, {"region": "cn"}).effect == DENY
    assert evaluate(rules, {"region": "br"}).rule_id == "not-in"


def test_in_accepts_list_and_set_and_unhashable_attribute() -> None:
    rules = [Rule("r", ALLOW, (Condition("tags", "in", [["a"], ["b"]]),))]
    assert evaluate(rules, {"tags": ["b"]}).effect == ALLOW
    assert evaluate([Rule("s", ALLOW, (Condition("v", "in", {1, 2}),))], {"v": 2}).effect == ALLOW


def test_ne_operator() -> None:
    rule = Rule("not-dev", ALLOW, (Condition("env", "ne", "dev"),))
    assert evaluate([rule], {"env": "prod"}).effect == ALLOW
    assert evaluate([rule], {"env": "dev"}).used_default is True


def test_missing_attribute_never_matches_negative_operators() -> None:
    rule = Rule("r", ALLOW, (Condition("env", "ne", "dev"),))
    decision = evaluate([rule], {})
    assert decision.used_default is True
    assert decision.trace[0].reasons == ("env missing -> no match",)


def test_evaluation_is_deterministic() -> None:
    rules = [_prod_allow(), Rule("deny", DENY)]
    attrs = {"env": "prod"}
    assert evaluate(rules, attrs) == evaluate(rules, attrs)
    assert explain(evaluate(rules, attrs)) == explain(evaluate(rules, attrs))


def test_evaluate_does_not_mutate_inputs() -> None:
    rules = [_prod_allow()]
    attrs = {"env": "prod"}
    evaluate(rules, attrs)
    assert attrs == {"env": "prod"}
    assert len(rules) == 1


def test_explain_renders_trace_and_decision() -> None:
    rules = [Rule("deny-dev", DENY, (Condition("env", "eq", "dev"),)), _prod_allow()]
    text = explain(evaluate(rules, {"env": "prod"}))
    assert text == (
        "deny-dev (deny): skip\n"
        "  - env='prod' eq 'dev' -> no match\n"
        "allow-prod (allow): MATCH\n"
        "  - env='prod' eq 'prod' -> match\n"
        "decision: allow by allow-prod"
    )


def test_explain_default_decision() -> None:
    text = explain(evaluate([], {}))
    assert text == "decision: deny by default"


def test_condition_rejects_invalid_attribute() -> None:
    for bad in ("", "   ", None, 3):
        with pytest.raises(PolicyEvalError, match="attribute"):
            Condition(bad, "eq", 1)  # type: ignore[arg-type]


def test_condition_rejects_unknown_operator() -> None:
    with pytest.raises(PolicyEvalError, match="operator"):
        Condition("env", "gt", 1)


@pytest.mark.parametrize("operator", ["in", "not_in"])
@pytest.mark.parametrize("value", ["prod", 5, None, {"a": 1}])
def test_collection_operators_require_collection(operator: str, value: object) -> None:
    with pytest.raises(PolicyEvalError, match="requires a tuple"):
        Condition("env", operator, value)


def test_rule_rejects_invalid_id_and_effect() -> None:
    with pytest.raises(PolicyEvalError, match="rule_id"):
        Rule("", ALLOW)
    with pytest.raises(PolicyEvalError, match="rule_id"):
        Rule(None, ALLOW)  # type: ignore[arg-type]
    with pytest.raises(PolicyEvalError, match="effect"):
        Rule("r", "permit")
    with pytest.raises(PolicyEvalError, match="effect"):
        Rule("r", None)  # type: ignore[arg-type]


def test_rule_rejects_non_condition_items_and_bad_container() -> None:
    with pytest.raises(PolicyEvalError, match="Condition objects"):
        Rule("r", ALLOW, (("env", "eq", "prod"),))  # type: ignore[arg-type]
    with pytest.raises(PolicyEvalError, match="tuple of Condition"):
        Rule("r", ALLOW, "env")  # type: ignore[arg-type]


def test_rule_accepts_list_conditions_and_normalises_to_tuple() -> None:
    rule = Rule("r", ALLOW, [Condition("env", "eq", "prod")])  # type: ignore[arg-type]
    assert isinstance(rule.conditions, tuple)
    assert evaluate([rule], {"env": "prod"}).effect == ALLOW


def test_evaluate_rejects_non_sequence_rules() -> None:
    with pytest.raises(PolicyEvalError, match="sequence"):
        evaluate(None, {})  # type: ignore[arg-type]
    with pytest.raises(PolicyEvalError, match="sequence"):
        evaluate("rules", {})  # type: ignore[arg-type]
    with pytest.raises(PolicyEvalError, match="sequence"):
        evaluate(_prod_allow(), {})  # type: ignore[arg-type]


def test_evaluate_rejects_non_rule_entries() -> None:
    with pytest.raises(PolicyEvalError, match="Rule objects"):
        evaluate([{"id": "r"}], {})  # type: ignore[list-item]


def test_evaluate_rejects_duplicate_rule_ids() -> None:
    with pytest.raises(PolicyEvalError, match="duplicate rule_id: 'r'"):
        evaluate([Rule("r", ALLOW), Rule("r", DENY)], {})


def test_evaluate_rejects_invalid_default() -> None:
    with pytest.raises(PolicyEvalError, match="default"):
        evaluate([], {}, default="maybe")


def test_evaluate_rejects_non_mapping_attributes() -> None:
    with pytest.raises(PolicyEvalError, match="mapping"):
        evaluate([], None)  # type: ignore[arg-type]
    with pytest.raises(PolicyEvalError, match="mapping"):
        evaluate([], [("env", "prod")])  # type: ignore[arg-type]


def test_evaluate_rejects_non_string_attribute_keys() -> None:
    with pytest.raises(PolicyEvalError, match="attribute name"):
        evaluate([], {1: "x"})  # type: ignore[dict-item]
    with pytest.raises(PolicyEvalError, match="attribute name"):
        evaluate([], {"  ": "x"})


def test_policy_eval_error_is_value_error() -> None:
    assert issubclass(PolicyEvalError, ValueError)


def test_parse_rules_happy_path() -> None:
    records = [
        {
            "id": "allow-prod",
            "effect": "allow",
            "when": [{"attribute": "env", "operator": "eq", "value": "prod"}],
        },
        {"id": "catch-all", "effect": "deny", "when": []},
    ]
    rules = parse_rules(records)
    assert rules == (
        Rule("allow-prod", ALLOW, (Condition("env", "eq", "prod"),)),
        Rule("catch-all", DENY, ()),
    )
    assert evaluate(rules, {"env": "prod"}).rule_id == "allow-prod"
    assert evaluate(rules, {"env": "dev"}).rule_id == "catch-all"


def test_parse_rules_empty_sequence() -> None:
    assert parse_rules([]) == ()


def test_parse_rules_rejects_non_sequence() -> None:
    with pytest.raises(PolicyEvalError, match="sequence"):
        parse_rules(None)  # type: ignore[arg-type]
    with pytest.raises(PolicyEvalError, match="sequence"):
        parse_rules("abc")  # type: ignore[arg-type]


def test_parse_rules_rejects_non_mapping_record() -> None:
    with pytest.raises(PolicyEvalError, match="rule record must be a mapping"):
        parse_rules(["allow"])  # type: ignore[list-item]


def test_parse_rules_rejects_missing_and_unknown_keys() -> None:
    with pytest.raises(PolicyEvalError, match="missing keys: when"):
        parse_rules([{"id": "r", "effect": "allow"}])
    with pytest.raises(PolicyEvalError, match="unknown keys: extra"):
        parse_rules([{"id": "r", "effect": "allow", "when": [], "extra": 1}])


def test_parse_rules_rejects_bad_when_container() -> None:
    with pytest.raises(PolicyEvalError, match="'when' must be a sequence"):
        parse_rules([{"id": "r", "effect": "allow", "when": "env"}])
    with pytest.raises(PolicyEvalError, match="'when' must be a sequence"):
        parse_rules([{"id": "r", "effect": "allow", "when": None}])


def test_parse_rules_rejects_malformed_condition_record() -> None:
    bad_conditions = [
        "env",
        {"attribute": "env", "operator": "eq"},
        {"attribute": "env", "operator": "eq", "value": 1, "x": 2},
    ]
    for condition in bad_conditions:
        with pytest.raises(PolicyEvalError):
            parse_rules([{"id": "r", "effect": "allow", "when": [condition]}])


def test_parse_rules_propagates_validation_errors() -> None:
    with pytest.raises(PolicyEvalError, match="effect"):
        parse_rules([{"id": "r", "effect": "permit", "when": []}])
    with pytest.raises(PolicyEvalError, match="operator"):
        parse_rules(
            [{"id": "r", "effect": "allow", "when": [{"attribute": "a", "operator": "gt", "value": 1}]}]
        )
    with pytest.raises(PolicyEvalError, match="requires a tuple"):
        parse_rules(
            [{"id": "r", "effect": "allow", "when": [{"attribute": "a", "operator": "in", "value": "x"}]}]
        )
