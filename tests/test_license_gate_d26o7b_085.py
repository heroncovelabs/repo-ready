import pytest

from repo_ready.license_gate_d26o7b_085 import (
    ALLOW,
    DENY,
    REVIEW,
    CompoundNode,
    LicensePolicy,
    LicenseRef,
    SpdxSyntaxError,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "WTFPL", "BSD-3-Clause"},
    denied={"AGPL-3.0-only", "Proprietary"},
    copyleft_review={"GPL-2.0-only", "LGPL-2.1-only"},
)


def decide(expr, policy=POLICY):
    return evaluate_expression(expr, policy)[0]


# --- C1: parsing -----------------------------------------------------------

def test_parse_single_id_returns_license_ref():
    assert parse_expression("MIT") == LicenseRef("MIT")


def test_parse_and_binds_tighter_than_or():
    node = parse_expression("A OR B AND C")
    assert isinstance(node, CompoundNode) and node.operator == "OR"
    assert node.operands[0] == LicenseRef("A")
    inner = node.operands[1]
    assert isinstance(inner, CompoundNode) and inner.operator == "AND"
    assert inner.operands == (LicenseRef("B"), LicenseRef("C"))


def test_parse_parentheses_override_precedence():
    node = parse_expression("(A OR B) AND C")
    assert node.operator == "AND"
    assert isinstance(node.operands[0], CompoundNode)
    assert node.operands[0].operator == "OR"


def test_parse_nested_parentheses():
    node = parse_expression("((A))")
    assert node == LicenseRef("A")


def test_parse_with_exception_attaches_to_license():
    node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
    assert node == LicenseRef("GPL-2.0-only", False, "Classpath-exception-2.0")


def test_parse_or_later_plus_suffix():
    assert parse_expression("GPL-2.0+") == LicenseRef("GPL-2.0", True)


def test_parse_with_inside_or_keeps_scope():
    node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
    assert node.operator == "OR"
    assert node.operands[0].exception == "Classpath-exception-2.0"


# --- C1/C4: nested AND/OR precedence in evaluation --------------------------

def test_or_of_allowed_and_denied_is_allow_precedence():
    # AND binds tighter: (MIT AND AGPL) is deny, OR MIT is allow.
    assert decide("MIT OR AGPL-3.0-only AND MIT") == ALLOW


def test_and_group_inside_or_uses_worst_of_group():
    # (MIT AND GPL-2.0-only) is review; OR with denied AGPL leaves review.
    assert decide("(MIT AND GPL-2.0-only) OR AGPL-3.0-only") == REVIEW


def test_parenthesised_or_inside_and_takes_worst_of_outer():
    # (MIT OR AGPL) is allow, AND review -> review.
    assert decide("(MIT OR AGPL-3.0-only) AND GPL-2.0-only") == REVIEW


def test_nested_precedence_full_tree():
    # Parsed as MIT OR ((GPL AND AGPL) OR (AGPL AND MIT)) -> allow.
    assert decide("MIT OR GPL-2.0-only AND AGPL-3.0-only OR AGPL-3.0-only AND MIT") == ALLOW


def test_or_takes_best_and_takes_worst():
    assert decide("AGPL-3.0-only OR WTFPL") == ALLOW
    assert decide("AGPL-3.0-only AND WTFPL") == DENY
    assert decide("GPL-2.0-only OR AGPL-3.0-only") == REVIEW
    assert decide("GPL-2.0-only AND MIT") == REVIEW


def test_unknown_operand_under_or_is_not_masked_by_denied_half():
    # Unknown license is denied; OR with another denied half stays denied.
    assert decide("AGPL-3.0-only OR Unknown-1.0") == DENY


# --- C1/C4: WITH exception handling -----------------------------------------

def test_whole_with_entry_overrides_denied_base():
    policy = LicensePolicy(
        allowed={"GPL-2.0-only WITH Classpath-exception-2.0"},
        denied={"GPL-2.0-only"},
    )
    assert decide("GPL-2.0-only WITH Classpath-exception-2.0", policy) == ALLOW
    assert decide("GPL-2.0-only", policy) == DENY


def test_with_falls_back_to_base_license_when_whole_not_listed():
    assert decide("GPL-2.0-only WITH Some-exception") == REVIEW


def test_with_entry_is_case_insensitive():
    policy = LicensePolicy(allowed={"gpl-2.0-only with classpath-exception-2.0"})
    assert decide("GPL-2.0-only WITH Classpath-exception-2.0", policy) == ALLOW


def test_with_exception_on_denied_base_without_whole_entry_is_denied():
    assert decide("AGPL-3.0-only WITH Font-exception-2.0") == DENY


# --- policy decisions per license -------------------------------------------

def test_policy_allow_passes():
    assert decide("MIT") == ALLOW


def test_policy_review_for_copyleft():
    assert decide("LGPL-2.1-only") == REVIEW


def test_policy_deny_for_denylist():
    assert decide("Proprietary") == DENY


def test_policy_unlisted_license_is_denied():
    assert decide("Something-Obscure-1.0") == DENY


def test_denylist_wins_over_allowlist():
    policy = LicensePolicy(allowed={"MIT"}, denied={"MIT"})
    assert decide("MIT", policy) == DENY


def test_denylist_wins_over_review():
    policy = LicensePolicy(copyleft_review={"GPL-2.0-only"}, denied={"GPL-2.0-only"})
    assert decide("GPL-2.0-only", policy) == DENY


def test_review_wins_over_allow():
    policy = LicensePolicy(allowed={"GPL-2.0-only"}, copyleft_review={"GPL-2.0-only"})
    assert decide("GPL-2.0-only", policy) == REVIEW


def test_ids_match_case_insensitively():
    assert decide("mit") == ALLOW
    assert decide("agpl-3.0-only") == DENY
    assert decide("gpl-2.0-ONLY") == REVIEW


def test_operators_accepted_in_lower_case():
    assert decide("agpl-3.0-only or wtfpl") == ALLOW


# --- C3 / C4: syntax errors --------------------------------------------------

@pytest.mark.parametrize(
    "expr",
    [
        "",
        "   ",
        "MIT AND",
        "OR MIT",
        "MIT OR OR APACHE",
        "(MIT",
        "MIT)",
        "()",
        "MIT XOR APACHE",
        "MIT && APACHE",
        "MIT WITH",
        "MIT WITH WITH X",
        "MIT WITH Foo+",
        "(MIT) WITH Foo",
        "MIT WITH A WITH B",
        "MIT Apache",
        "MIT,APACHE",
        "+",
    ],
)
def test_malformed_expressions_raise_syntax_error(expr):
    with pytest.raises(SpdxSyntaxError):
        parse_expression(expr)


def test_non_string_expression_raises_syntax_error():
    with pytest.raises(SpdxSyntaxError):
        parse_expression(None)  # type: ignore[arg-type]


def test_unknown_operator_error_is_dedicated_and_value_error():
    with pytest.raises(SpdxSyntaxError) as info:
        parse_expression("MIT XOR APACHE")
    assert isinstance(info.value, ValueError)


# --- C2 / C4: component inventory policy pass/fail ---------------------------

def test_inventory_all_allowed_passes():
    report = evaluate_inventory(
        [{"name": "a", "license": "MIT"}, {"name": "b", "version": "1", "license": "Apache-2.0"}],
        POLICY,
    )
    assert report.passed is True
    assert [d.decision for d in report.decisions] == [ALLOW, ALLOW]
    assert report.decisions[1].version == "1"


def test_inventory_denied_component_fails_gate():
    report = evaluate_inventory([{"name": "a", "license": "MIT"}, {"name": "b", "license": "AGPL-3.0-only"}], POLICY)
    assert report.passed is False
    assert [d.name for d in report.by_decision(DENY)] == ["b"]


def test_inventory_review_component_fails_gate():
    report = evaluate_inventory([{"name": "g", "license": "GPL-2.0-only"}], POLICY)
    assert report.passed is False
    assert report.decisions[0].decision == REVIEW


def test_inventory_missing_license_denied_others_still_judged():
    report = evaluate_inventory(
        [{"name": "nolic"}, {"name": "ok", "license": "MIT"}, {"name": "bad", "license": "MIT OR"}],
        POLICY,
    )
    by_name = {d.name: d for d in report.decisions}
    assert by_name["nolic"].decision == DENY
    assert "missing" in by_name["nolic"].reason
    assert by_name["ok"].decision == ALLOW
    assert by_name["bad"].decision == DENY
    assert "malformed" in by_name["bad"].reason
    assert report.passed is False


def test_component_with_non_string_license_is_denied():
    d = evaluate_component({"name": "x", "license": 42}, POLICY)
    assert d.decision == DENY


def test_component_with_empty_license_is_denied():
    assert evaluate_component({"name": "x", "license": "   "}, POLICY).decision == DENY


def test_component_not_a_mapping_is_denied():
    assert evaluate_component("MIT", POLICY).decision == DENY  # type: ignore[arg-type]


def test_empty_inventory_passes():
    assert evaluate_inventory([], POLICY).passed is True


def test_decision_reason_is_reported():
    d = evaluate_component({"name": "x", "license": "AGPL-3.0-only"}, POLICY)
    assert "denylist" in d.reason
