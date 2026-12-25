"""Tests for the SPDX expression evaluator and license policy gate."""

from __future__ import annotations

import pytest

from repo_ready.license_gate_d24e1_240 import (
    AndExpr,
    Component,
    LicenseExpressionError,
    LicensePolicy,
    License,
    OrExpr,
    SPDXSyntaxError,
    UnknownOperatorError,
    WithException,
    classify_license,
    evaluate,
    evaluate_component,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=("MIT", "Apache-2.0", "BSD-3-Clause"),
    denylist=("SSPL-1.0",),
    copyleft=("GPL-3.0",),
)


def _rank_by_allowlist(lic: License) -> int:
    return 1 if lic.spdx_id in ("MIT", "Apache-2.0") else 0


# --- parsing and precedence -------------------------------------------------


def test_and_binds_tighter_than_or() -> None:
    node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
    assert node == OrExpr(
        License("MIT"), AndExpr(License("Apache-2.0"), License("BSD-3-Clause"))
    )


def test_parentheses_override_precedence() -> None:
    node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
    assert node == AndExpr(
        OrExpr(License("MIT"), License("Apache-2.0")), License("BSD-3-Clause")
    )


def test_nested_and_or_precedence() -> None:
    node = parse_expression("A OR (B AND (C OR D)) AND E")
    expected = OrExpr(
        License("A"),
        AndExpr(
            AndExpr(License("B"), OrExpr(License("C"), License("D"))),
            License("E"),
        ),
    )
    assert node == expected


def test_with_exception_binds_to_license() -> None:
    node = parse_expression("GPL-2.0 WITH Classpath-exception-2.0 OR MIT")
    assert node == OrExpr(
        WithException(License("GPL-2.0"), "Classpath-exception-2.0"), License("MIT")
    )


def test_or_later_suffix() -> None:
    assert parse_expression("GPL-2.0+") == License("GPL-2.0", or_later=True)


def test_single_license_and_whitespace() -> None:
    assert parse_expression("  MIT  ") == License("MIT")


# --- evaluation --------------------------------------------------------------


def test_evaluate_or_takes_best_and_takes_worst() -> None:
    assert evaluate(parse_expression("GPL-3.0 OR MIT"), _rank_by_allowlist) == 1
    assert evaluate(parse_expression("GPL-3.0 AND MIT"), _rank_by_allowlist) == 0


def test_evaluate_with_scores_underlying_license() -> None:
    node = parse_expression("MIT WITH Some-exception")
    assert evaluate(node, _rank_by_allowlist) == 1


# --- policy pass / fail ------------------------------------------------------


def test_allowlisted_license_passes() -> None:
    decision = evaluate_component(Component("pkg", "MIT"), POLICY)
    assert decision.status == "allow"
    assert decision.expression == "MIT"


def test_unlisted_license_fails_closed() -> None:
    assert evaluate_component(Component("pkg", "WTFPL"), POLICY).status == "deny"


def test_denylisted_license_denied_even_in_or() -> None:
    decision = evaluate_component(Component("pkg", "SSPL-1.0 OR MIT"), POLICY)
    assert decision.status == "allow"  # OR picks the allowed alternative
    decision = evaluate_component(Component("pkg", "SSPL-1.0 AND MIT"), POLICY)
    assert decision.status == "deny"


def test_copyleft_requires_review() -> None:
    assert evaluate_component(Component("pkg", "GPL-3.0"), POLICY).status == "review"
    assert evaluate_component(Component("pkg", "GPL-3.0 AND MIT"), POLICY).status == "review"
    assert evaluate_component(Component("pkg", "GPL-3.0 OR MIT"), POLICY).status == "allow"


def test_denylist_beats_copyleft_and_allowlist() -> None:
    policy = LicensePolicy(allowlist=("X",), denylist=("X",), copyleft=("X",))
    assert classify_license("X", policy) == 0


def test_matching_is_case_insensitive() -> None:
    assert evaluate_component(Component("pkg", "mit"), POLICY).status == "allow"


def test_missing_license_is_denied() -> None:
    for value in (None, "", "   "):
        decision = evaluate_component(Component("pkg", value), POLICY)
        assert decision.status == "deny"
        assert decision.reason == "no license declared"


def test_inventory_pass_and_fail() -> None:
    ok = evaluate_inventory([Component("a", "MIT"), Component("b", "Apache-2.0")], POLICY)
    assert ok.passed is True
    assert ok.failing == ()

    bad = evaluate_inventory(
        [Component("a", "MIT"), Component("b", "GPL-3.0"), Component("c", None)], POLICY
    )
    assert bad.passed is False
    assert [d.name for d in bad.failing] == ["b", "c"]
    assert [d.status for d in bad.decisions] == ["allow", "review", "deny"]


def test_empty_inventory_passes() -> None:
    assert evaluate_inventory([], POLICY).passed is True


def test_default_policy_used_when_none() -> None:
    assert evaluate_component(Component("pkg", "BSD-3-Clause")).status == "allow"


# --- syntax errors ----------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "MIT AND",
        "OR MIT",
        "MIT OR",
        "(MIT",
        "MIT)",
        "()",
        "MIT (Apache-2.0)",
        "(MIT) WITH Classpath-exception-2.0",
        "MIT WITH",
        "MIT WITH (x)",
        "MIT WITH GPL-2.0+",
        "+",
        "MIT,Apache-2.0",
        "MIT AND AND Apache-2.0",
    ],
)
def test_malformed_expressions_raise_syntax_error(text: str) -> None:
    with pytest.raises(SPDXSyntaxError):
        parse_expression(text)


@pytest.mark.parametrize("text", ["MIT and Apache-2.0", "MIT or BSD-3-Clause", "MIT with X"])
def test_lowercase_operators_are_unknown(text: str) -> None:
    with pytest.raises(UnknownOperatorError):
        parse_expression(text)


@pytest.mark.parametrize("text", ["MIT && Apache-2.0", "MIT || MIT", "!MIT", "MIT NOT BSD-3-Clause", "MIT XOR X"])
def test_unknown_operators_raise_dedicated_error(text: str) -> None:
    with pytest.raises(UnknownOperatorError):
        parse_expression(text)


def test_errors_are_license_expression_errors() -> None:
    with pytest.raises(LicenseExpressionError):
        parse_expression("MIT AND")
    with pytest.raises(LicenseExpressionError):
        parse_expression("MIT && X")


def test_non_string_expression_rejected() -> None:
    with pytest.raises(SPDXSyntaxError):
        parse_expression(None)  # type: ignore[arg-type]


def test_excessive_nesting_rejected_not_recursion_error() -> None:
    text = "(" * 200 + "MIT" + ")" * 200
    with pytest.raises(SPDXSyntaxError):
        parse_expression(text)


def test_malformed_component_aborts_inventory() -> None:
    with pytest.raises(LicenseExpressionError):
        evaluate_inventory([Component("a", "MIT"), Component("b", "MIT AND")], POLICY)
