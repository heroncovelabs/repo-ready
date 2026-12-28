from __future__ import annotations

import pytest

from repo_ready.d28c_policy_eval_227 import (
    ALLOW,
    DENY,
    Decision,
    PolicyEvalError,
    Rule,
    RuleTrace,
    evaluate,
    parse_rules,
)

TABLE = [
    {"id": "deny-prod-public", "effect": "deny", "when": {"env": "prod", "public": True}},
    {"id": "allow-prod", "effect": "allow", "when": {"env": "prod"}},
    {"id": "allow-tier-1", "effect": "allow", "when": {"tier": 1}},
]


def test_parse_rules_preserves_order_and_sorts_conditions() -> None:
    rules = parse_rules(TABLE)
    assert [rule.rule_id for rule in rules] == ["deny-prod-public", "allow-prod", "allow-tier-1"]
    assert rules[0].conditions == (("env", "prod"), ("public", True))


def test_parse_rules_empty_table() -> None:
    assert parse_rules([]) == ()


def test_first_match_wins_with_trace() -> None:
    decision = evaluate(parse_rules(TABLE), {"env": "prod", "public": False})
    assert decision == Decision(
        effect=ALLOW,
        rule_id="allow-prod",
        trace=(
            RuleTrace("deny-prod-public", False, "attribute 'public' is False, expected True"),
            RuleTrace("allow-prod", True, "all 1 condition matched"),
        ),
    )
    assert decision.allowed


def test_earlier_deny_shadows_later_allow() -> None:
    decision = evaluate(parse_rules(TABLE), {"env": "prod", "public": True})
    assert decision.effect == DENY
    assert decision.rule_id == "deny-prod-public"
    assert decision.trace == (RuleTrace("deny-prod-public", True, "all 2 conditions matched"),)
    assert not decision.allowed


def test_no_match_falls_back_to_default() -> None:
    rules = parse_rules(TABLE)
    decision = evaluate(rules, {"env": "dev"})
    assert decision.effect == DENY
    assert decision.rule_id is None
    assert [entry.reason for entry in decision.trace] == [
        "attribute 'env' is 'dev', expected 'prod'",
        "attribute 'env' is 'dev', expected 'prod'",
        "attribute 'tier' is missing",
    ]
    assert evaluate(rules, {"env": "dev"}, default=ALLOW).effect == ALLOW


def test_empty_rules_and_attributes() -> None:
    assert evaluate((), {}) == Decision(DENY, None, ())
    decision = evaluate(parse_rules(TABLE), {})
    assert decision.rule_id is None
    assert decision.trace[0].reason == "attribute 'env' is missing"


def test_catch_all_rule_matches_anything() -> None:
    rules = parse_rules([{"id": "fallback", "effect": "allow"}])
    decision = evaluate(rules, {})
    assert decision.trace == (RuleTrace("fallback", True, "catch-all rule"),)
    assert decision.effect == ALLOW


def test_values_compare_by_exact_type() -> None:
    rules = parse_rules(TABLE)
    assert evaluate(rules, {"tier": True}).rule_id is None
    assert evaluate(rules, {"tier": "1"}).rule_id is None
    assert evaluate(rules, {"tier": 1}).rule_id == "allow-tier-1"
    assert evaluate(rules, {"tier": 0}).rule_id is None


def test_conditions_checked_in_sorted_order() -> None:
    rules = parse_rules([{"id": "r", "effect": "allow", "when": {"zone": "a", "app": "x"}}])
    decision = evaluate(rules, {"zone": "b", "app": "y"})
    assert decision.trace[0].reason == "attribute 'app' is 'y', expected 'x'"


def test_explain_is_deterministic() -> None:
    rules = parse_rules(TABLE)
    attributes = {"env": "prod", "public": False}
    text = evaluate(rules, attributes).explain()
    assert text == (
        "deny-prod-public: skip (attribute 'public' is False, expected True)\n"
        "allow-prod: match (all 1 condition matched)\n"
        "decision: allow by rule 'allow-prod'"
    )
    assert evaluate(rules, attributes).explain() == text
    assert evaluate((), {}).explain() == "decision: deny by default"


def test_rule_direct_construction() -> None:
    rule = Rule("r", ALLOW, (("a", 1), ("b", "x")))
    assert evaluate([rule], {"a": 1, "b": "x"}).rule_id == "r"


@pytest.mark.parametrize(
    "records, message",
    [
        ("rules", "sequence of records"),
        ({"id": "r"}, "sequence of records"),
        (["oops"], "record must be a mapping"),
        ([{"id": "r"}], "missing keys ['effect']"),
        ([{"effect": "allow"}], "missing keys ['id']"),
        ([{"id": "r", "effect": "allow", "extra": 1}], "unknown keys ['extra']"),
        ([{"id": "", "effect": "allow"}], "rule id must be a non-empty string"),
        ([{"id": "  ", "effect": "allow"}], "rule id must be a non-empty string"),
        ([{"id": 7, "effect": "allow"}], "rule id must be a non-empty string"),
        ([{"id": "r", "effect": "ALLOW"}], "effect must be one of"),
        ([{"id": "r", "effect": None}], "effect must be one of"),
        ([{"id": "r", "effect": "allow", "when": ["env"]}], "'when' must be a mapping"),
        ([{"id": "r", "effect": "allow", "when": {"": "x"}}], "non-empty strings"),
        ([{"id": "r", "effect": "allow", "when": {3: "x"}}], "non-empty strings"),
        ([{"id": "r", "effect": "allow", "when": {"env": 1.5}}], "string, integer or boolean"),
        ([{"id": "r", "effect": "allow", "when": {"env": None}}], "string, integer or boolean"),
        (
            [{"id": "r", "effect": "allow"}, {"id": "r", "effect": "deny"}],
            "rule #1: duplicate rule id 'r'",
        ),
    ],
)
def test_parse_rules_rejects_malformed_records(records: object, message: str) -> None:
    with pytest.raises(PolicyEvalError) as excinfo:
        parse_rules(records)  # type: ignore[arg-type]
    assert message in str(excinfo.value)


@pytest.mark.parametrize(
    "conditions, message",
    [
        ([("a", 1)], "must be a tuple"),
        (("a",), "(name, value) pair"),
        ((("a", 1, 2),), "(name, value) pair"),
        ((("b", 1), ("a", 2)), "unique and sorted"),
        ((("a", 1), ("a", 2)), "unique and sorted"),
        ((("a", [1]),), "string, integer or boolean"),
    ],
)
def test_rule_rejects_bad_conditions(conditions: object, message: str) -> None:
    with pytest.raises(PolicyEvalError) as excinfo:
        Rule("r", ALLOW, conditions)  # type: ignore[arg-type]
    assert message in str(excinfo.value)


@pytest.mark.parametrize(
    "rules, attributes, default, message",
    [
        ((), {}, "maybe", "default: effect must be one of"),
        ("rules", {}, DENY, "sequence of Rule objects"),
        ([{"id": "r", "effect": "allow"}], {}, DENY, "rule #0: expected a Rule"),
        ((), ["env"], DENY, "attributes must be a mapping"),
        ((), {"": "x"}, DENY, "non-empty strings"),
        ((), {"env": 2.0}, DENY, "attribute 'env': value must be"),
        ((), {"env": None}, DENY, "attribute 'env': value must be"),
    ],
)
def test_evaluate_rejects_invalid_input(
    rules: object, attributes: object, default: str, message: str
) -> None:
    with pytest.raises(PolicyEvalError) as excinfo:
        evaluate(rules, attributes, default)  # type: ignore[arg-type]
    assert message in str(excinfo.value)
