import pytest

from repo_ready.license_gate_d25o6b_034 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    decide_license,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denied=frozenset({"AGPL-3.0-only", "GPL-2.0-only"}),
    review=frozenset({"LGPL-2.1-only", "MPL-2.0"}),
)


def dec(expr: str) -> str:
    return evaluate_expression(expr, POLICY).decision


# --- C1: parsing ---------------------------------------------------------

def test_parse_single_license_id():
    assert parse_expression("MIT") == License("MIT")


def test_parse_and_binds_tighter_than_or():
    tree = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
    assert tree == Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause")))))


def test_parse_parentheses_override_precedence():
    tree = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
    assert tree == And((Or((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause")))


def test_parse_with_binds_to_its_license():
    tree = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
    assert tree == Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")))


def test_parse_nested_parentheses():
    tree = parse_expression("((MIT))")
    assert tree == License("MIT")


def test_plus_suffix_is_part_of_id():
    assert parse_expression("GPL-2.0+") == License("GPL-2.0+")


# --- C4: nested AND/OR precedence ----------------------------------------

def test_or_takes_best_of_operands():
    assert dec("MIT OR AGPL-3.0-only") == ALLOW


def test_and_takes_worst_of_operands():
    assert dec("MIT AND LGPL-2.1-only") == REVIEW


def test_and_with_denied_operand_denies():
    assert dec("MIT AND AGPL-3.0-only") == DENY


def test_and_binds_tighter_than_or_in_evaluation():
    # MIT OR (AGPL AND LGPL) -> min(allow, max(deny, review)) = allow
    assert dec("MIT OR AGPL-3.0-only AND LGPL-2.1-only") == ALLOW
    # (MIT OR AGPL) AND LGPL -> max(allow, review) = review
    assert dec("(MIT OR AGPL-3.0-only) AND LGPL-2.1-only") == REVIEW


def test_nested_or_inside_and_inside_or():
    expr = "(AGPL-3.0-only OR WTFPL) OR (MIT AND (BSD-3-Clause OR Apache-2.0))"
    assert dec(expr) == ALLOW


def test_or_of_denied_and_unknown_is_denied():
    # Regression: must not pass just because one half is forbidden and the other unknown.
    assert dec("AGPL-3.0-only OR WTFPL") == DENY


# --- C4: WITH exceptions --------------------------------------------------

def test_whole_with_expression_can_be_allowed_though_base_is_denied():
    assert decide_license("GPL-2.0-only", POLICY) == DENY
    assert dec("GPL-2.0-only WITH Classpath-exception-2.0") == ALLOW


def test_with_expression_falls_back_to_base_license():
    # Whole term unlisted: base GPL-2.0-only (denied) decides.
    assert dec("GPL-2.0-only WITH GCC-exception-3.1") == DENY


def test_with_expression_falls_back_to_allowed_base():
    assert dec("MIT WITH Some-exception") == ALLOW


def test_with_whole_term_listed_in_review_wins_over_allowed_base():
    policy = LicensePolicy(allowed=frozenset({"MIT"}), review=frozenset({"MIT WITH Odd-exception"}))
    assert evaluate_expression("MIT WITH Odd-exception", policy).decision == REVIEW


def test_with_on_parenthesised_group_is_rejected():
    with pytest.raises(LicenseExpressionError):
        parse_expression("(MIT OR Apache-2.0) WITH Classpath-exception-2.0")


def test_double_with_is_rejected():
    with pytest.raises(LicenseExpressionError):
        parse_expression("MIT WITH A WITH B")


# --- C4: policy pass/fail ------------------------------------------------

def test_allowed_license_passes():
    assert dec("Apache-2.0") == ALLOW


def test_denied_license_fails():
    assert dec("AGPL-3.0-only") == DENY


def test_unlisted_license_is_denied():
    assert dec("WTFPL") == DENY


def test_review_license_requires_review():
    assert dec("MPL-2.0") == REVIEW


def test_denylist_wins_over_allowlist():
    policy = LicensePolicy(allowed=frozenset({"MIT"}), denied=frozenset({"MIT"}))
    assert evaluate_expression("MIT", policy).decision == DENY


def test_denylist_wins_over_review():
    policy = LicensePolicy(review=frozenset({"X-1.0"}), denied=frozenset({"X-1.0"}))
    assert decide_license("X-1.0", policy) == DENY


def test_ids_match_case_insensitively():
    assert dec("mit") == ALLOW
    assert dec("agpl-3.0-ONLY") == DENY
    assert dec("gpl-2.0-only WITH classpath-EXCEPTION-2.0") == ALLOW


def test_inventory_per_component_decisions():
    result = evaluate_inventory(
        [
            {"name": "a", "license": "MIT"},
            {"name": "b", "license": "AGPL-3.0-only"},
            {"name": "c", "license": "MPL-2.0"},
        ],
        POLICY,
    )
    assert [d.decision for d in result.decisions] == [ALLOW, DENY, REVIEW]
    assert [d.name for d in result.decisions] == ["a", "b", "c"]
    assert not result.passed
    assert [d.name for d in result.failures] == ["b", "c"]


def test_inventory_passes_when_all_allowed():
    result = evaluate_inventory([{"name": "a", "license": "MIT OR Apache-2.0"}], POLICY)
    assert result.passed
    assert result.failures == ()


def test_inventory_empty_passes():
    assert evaluate_inventory([], POLICY).passed


def test_inventory_missing_license_denied_others_still_judged():
    result = evaluate_inventory(
        [{"name": "a"}, {"name": "b", "license": "  "}, {"name": "c", "license": "MIT"}], POLICY
    )
    assert [d.decision for d in result.decisions] == [DENY, DENY, ALLOW]
    assert "missing license" in result.decisions[0].reason


def test_inventory_malformed_expression_denied_others_still_judged():
    result = evaluate_inventory(
        [{"name": "bad", "license": "MIT AND (Apache-2.0"}, {"name": "ok", "license": "MIT"}], POLICY
    )
    assert result.decisions[0].decision == DENY
    assert "malformed" in result.decisions[0].reason
    assert result.decisions[1].decision == ALLOW


def test_inventory_non_mapping_component_denied():
    result = evaluate_inventory(["not-a-mapping", {"name": "ok", "license": "MIT"}], POLICY)
    assert [d.decision for d in result.decisions] == [DENY, ALLOW]


def test_inventory_non_string_license_denied():
    result = evaluate_inventory([{"name": "x", "license": 42}], POLICY)
    assert result.decisions[0].decision == DENY


def test_inventory_reason_lists_leaf_decisions():
    result = evaluate_inventory([{"name": "x", "license": "MIT OR AGPL-3.0-only"}], POLICY)
    reason = result.decisions[0].reason
    assert "MIT: allow" in reason and "AGPL-3.0-only: deny" in reason


# --- C3 / C4: syntax errors and unknown operators -------------------------

@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "MIT AND",
        "AND MIT",
        "MIT OR",
        "(MIT",
        "MIT)",
        "()",
        "MIT ()",
        "MIT Apache-2.0",
        "MIT XOR Apache-2.0",
        "MIT & Apache-2.0",
        "MIT, Apache-2.0",
        "MIT WITH",
        "WITH Classpath-exception-2.0",
        "MIT WITH Classpath-exception-2.0+",
        "+MIT",
        "MIT AND+ Apache-2.0",
    ],
)
def test_syntax_errors_raise_dedicated_error(text):
    with pytest.raises(LicenseExpressionError):
        parse_expression(text)


def test_unknown_lowercase_operator_is_rejected():
    with pytest.raises(LicenseExpressionError, match="unknown operator"):
        parse_expression("MIT and Apache-2.0")


def test_unknown_operator_word_is_rejected():
    with pytest.raises(LicenseExpressionError, match="unknown operator"):
        parse_expression("MIT XOR Apache-2.0")


def test_non_string_expression_is_rejected():
    with pytest.raises(LicenseExpressionError):
        parse_expression(None)  # type: ignore[arg-type]


def test_evaluate_raises_on_malformed_expression():
    with pytest.raises(LicenseExpressionError):
        evaluate_expression("MIT OR", POLICY)
