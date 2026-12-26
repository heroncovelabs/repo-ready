import pytest

from repo_ready.license_gate_d26o7b_122 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpr,
    Component,
    LicensePolicy,
    LicenseRef,
    OrExpr,
    SPDXExpressionError,
    UnknownOperatorError,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_spdx_expression,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "BSD-3-Clause", "WTFPL"},
    denied={"AGPL-3.0-only", "GPL-2.0-only"},
    review={"LGPL-2.1-only", "MPL-2.0"},
)


# --- C1: parser structure ---------------------------------------------------


def test_parser_and_binds_tighter_than_or():
    node = parse_spdx_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
    assert isinstance(node, OrExpr)
    assert node.left == LicenseRef("MIT")
    assert isinstance(node.right, AndExpr)


def test_parser_parentheses_override_precedence():
    node = parse_spdx_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
    assert isinstance(node, AndExpr)
    assert isinstance(node.left, OrExpr)


def test_parser_with_attaches_to_single_license_id():
    node = parse_spdx_expression("GPL-2.0-only WITH Classpath-exception-2.0")
    assert node == LicenseRef("GPL-2.0-only", "Classpath-exception-2.0")


def test_parser_or_later_plus_suffix_is_part_of_id():
    assert parse_spdx_expression("GPL-2.0+") == LicenseRef("GPL-2.0+")


# --- C4: nested AND/OR precedence ------------------------------------------


def test_nested_and_or_precedence_evaluation():
    # AND binds tighter: MIT OR (Apache AND denied) -> MIT wins -> allow.
    result = evaluate_expression("MIT OR Apache-2.0 AND GPL-2.0-only", POLICY)
    assert result.decision == ALLOW


def test_nested_parentheses_change_outcome():
    # (MIT OR Apache) AND GPL-2.0-only -> strictest -> deny.
    result = evaluate_expression(
        "(MIT OR Apache-2.0) AND GPL-2.0-only", POLICY
    )
    assert result.decision == DENY


def test_deeply_nested_precedence():
    result = evaluate_expression(
        "((MIT AND (BSD-3-Clause OR GPL-2.0-only)) OR (AGPL-3.0-only AND MIT))",
        POLICY,
    )
    assert result.decision == ALLOW


# --- C4: WITH exceptions ----------------------------------------------------


def test_with_whole_entry_overrides_denied_base():
    policy = LicensePolicy(
        allowed={"GPL-2.0-only WITH Classpath-exception-2.0"},
        denied={"GPL-2.0-only"},
    )
    assert evaluate_expression(
        "GPL-2.0-only WITH Classpath-exception-2.0", policy
    ).decision == ALLOW
    assert evaluate_expression("GPL-2.0-only", policy).decision == DENY


def test_with_falls_back_to_license_alone_when_whole_unlisted():
    result = evaluate_expression(
        "MIT WITH LLVM-exception", POLICY
    )
    assert result.decision == ALLOW
    assert "MIT" in result.reasons[0]


def test_with_unlisted_base_is_denied():
    result = evaluate_expression(
        "Unknown-1.0 WITH Some-exception", POLICY
    )
    assert result.decision == DENY


def test_with_on_parenthesised_group_is_rejected():
    with pytest.raises(SPDXExpressionError):
        parse_spdx_expression("(MIT OR Apache-2.0) WITH LLVM-exception")


# --- C2: per-license decisions and combination -------------------------------


def test_denylist_wins_over_allowlist_and_review():
    policy = LicensePolicy(
        allowed={"X-1.0"}, review={"X-1.0"}, denied={"X-1.0"}
    )
    assert evaluate_expression("X-1.0", policy).decision == DENY


def test_review_list_beats_allowlist():
    policy = LicensePolicy(allowed={"X-1.0"}, review={"X-1.0"})
    assert evaluate_expression("X-1.0", policy).decision == REVIEW


def test_unlisted_license_is_denied():
    assert evaluate_expression("Nope-1.0", POLICY).decision == DENY


def test_or_with_denied_and_unknown_is_not_allowed():
    # Regression: 'AGPL-3.0-only OR WTFPL' must not pass while the other
    # half is forbidden and the other unknown.
    assert evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY).decision == ALLOW
    policy = LicensePolicy(allowed=set(), denied={"AGPL-3.0-only"})
    assert evaluate_expression("AGPL-3.0-only OR Unknown-1.0", policy).decision == DENY


def test_or_takes_most_lenient_and_takes_strictest():
    assert evaluate_expression("MPL-2.0 OR MIT", POLICY).decision == ALLOW
    assert evaluate_expression("MPL-2.0 AND MIT", POLICY).decision == REVIEW
    assert evaluate_expression("MPL-2.0 AND GPL-2.0-only", POLICY).decision == DENY


def test_case_insensitive_ids():
    assert evaluate_expression("mit OR apache-2.0", POLICY).decision == ALLOW
    assert evaluate_expression("agpl-3.0-ONLY", POLICY).decision == DENY


def test_policy_pass_and_fail_for_inventory():
    ok = evaluate_inventory(
        [Component("a", "MIT"), Component("b", "Apache-2.0 OR GPL-2.0-only")],
        POLICY,
    )
    assert ok.passed
    assert ok.failures == ()

    bad = evaluate_inventory(
        [Component("a", "MIT"), Component("b", "GPL-2.0-only")], POLICY
    )
    assert not bad.passed
    assert [d.name for d in bad.failures] == ["b"]


def test_review_component_fails_gate():
    result = evaluate_inventory([Component("c", "MPL-2.0")], POLICY)
    assert not result.passed
    assert result.decisions[0].decision == REVIEW


def test_per_component_decisions_are_reported():
    result = evaluate_inventory(
        [
            Component("ok", "MIT"),
            Component("rev", "LGPL-2.1-only"),
            Component("bad", "AGPL-3.0-only"),
        ],
        POLICY,
    )
    decisions = {d.name: d.decision for d in result.decisions}
    assert decisions == {"ok": ALLOW, "rev": REVIEW, "bad": DENY}
    assert all(d.reason for d in result.decisions)


def test_missing_license_denied_others_still_judged():
    result = evaluate_inventory(
        [Component("none", None), Component("blank", "  "), Component("ok", "MIT")],
        POLICY,
    )
    decisions = {d.name: d for d in result.decisions}
    assert decisions["none"].decision == DENY
    assert "missing" in decisions["none"].reason
    assert decisions["blank"].decision == DENY
    assert decisions["ok"].decision == ALLOW


def test_malformed_license_denied_with_reason_without_raising():
    d = evaluate_component(Component("broken", "MIT AND"), POLICY)
    assert d.decision == DENY
    assert "malformed" in d.reason


def test_policy_ids_normalised_case_and_whitespace():
    policy = LicensePolicy(allowed={"  mit  "})
    assert evaluate_expression("MIT", policy).decision == ALLOW


# --- C3 and C4: syntax errors fail closed -----------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "MIT AND",
        "OR MIT",
        "MIT OR OR Apache-2.0",
        "(MIT OR Apache-2.0",
        "MIT OR Apache-2.0)",
        "()",
        "MIT WITH",
        "MIT WITH WITH Foo",
        "MIT & Apache-2.0",
        "MIT,Apache-2.0",
    ],
)
def test_syntax_errors_raise(text):
    with pytest.raises(SPDXExpressionError):
        parse_spdx_expression(text)


def test_non_string_expression_raises():
    with pytest.raises(SPDXExpressionError):
        parse_spdx_expression(None)  # type: ignore[arg-type]


def test_unknown_operator_raises_dedicated_error():
    with pytest.raises(UnknownOperatorError):
        parse_spdx_expression("MIT XOR Apache-2.0")
    with pytest.raises(UnknownOperatorError):
        parse_spdx_expression("MIT and Apache-2.0")


def test_unknown_operator_is_a_syntax_error_subclass():
    assert issubclass(UnknownOperatorError, SPDXExpressionError)


def test_unknown_operator_in_inventory_is_denied_not_raised():
    d = evaluate_component(Component("x", "MIT XOR Apache-2.0"), POLICY)
    assert d.decision == DENY
    assert "malformed" in d.reason
