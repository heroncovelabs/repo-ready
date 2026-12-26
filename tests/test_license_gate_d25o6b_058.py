"""Unit tests for the SPDX expression evaluator and license policy gate."""

from __future__ import annotations

import pytest

from repo_ready.license_gate_d25o6b_058 import (
    ALLOW,
    DENY,
    ERROR,
    REVIEW,
    And,
    LicenseRef,
    LicensePolicy,
    Or,
    SpdxSyntaxError,
    UnknownOperatorError,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

MIT = LicenseRef("MIT")
APACHE = LicenseRef("Apache-2.0")
GPL = LicenseRef("GPL-3.0")


def _ids(*allowed: str):
    names = {item.lower() for item in allowed}
    return lambda ref: ref.license_id.lower() in names


# --- parsing and precedence -------------------------------------------------


def test_and_binds_tighter_than_or():
    assert parse_expression("MIT OR Apache-2.0 AND GPL-3.0") == Or(
        MIT, And(APACHE, GPL)
    )


def test_parentheses_override_precedence():
    assert parse_expression("(MIT OR Apache-2.0) AND GPL-3.0") == And(
        Or(MIT, APACHE), GPL
    )


def test_nested_and_or_precedence_evaluation():
    expr = "MIT OR (Apache-2.0 AND (GPL-3.0 OR MIT))"
    assert evaluate_expression(expr, _ids("MIT"))
    assert not evaluate_expression(expr, _ids("Apache-2.0"))
    assert evaluate_expression(expr, _ids("Apache-2.0", "GPL-3.0"))


def test_and_is_left_associative_and_or_chains():
    assert parse_expression("MIT AND Apache-2.0 AND GPL-3.0") == And(
        And(MIT, APACHE), GPL
    )
    assert parse_expression("MIT OR Apache-2.0 OR GPL-3.0") == Or(
        Or(MIT, APACHE), GPL
    )


def test_with_exception_binds_to_license():
    assert parse_expression("GPL-3.0 WITH Classpath-exception-2.0") == LicenseRef(
        "GPL-3.0", "Classpath-exception-2.0"
    )


def test_with_binds_tighter_than_and_and_or():
    assert parse_expression("MIT AND GPL-3.0 WITH exc OR Apache-2.0") == Or(
        And(MIT, LicenseRef("GPL-3.0", "exc")), APACHE
    )


def test_with_exception_evaluates_like_its_license():
    expr = "GPL-3.0 WITH Classpath-exception-2.0 OR MIT"
    assert evaluate_expression(expr, _ids("GPL-3.0"))
    assert not evaluate_expression(expr, _ids("Apache-2.0"))


def test_or_later_suffix_is_kept_in_identifier():
    assert parse_expression("GPL-2.0+") == LicenseRef("GPL-2.0+")


def test_whitespace_is_flexible():
    assert parse_expression("  (MIT)AND(Apache-2.0)  ") == And(MIT, APACHE)


def test_evaluate_accepts_prebuilt_node():
    assert evaluate_expression(And(MIT, APACHE), _ids("MIT", "Apache-2.0"))


# --- syntax errors (fail closed) -------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        "MIT AND",
        "OR MIT",
        "MIT OR",
        "MIT AND AND Apache-2.0",
        "(MIT",
        "MIT)",
        "()",
        "(MIT))",
        "MIT WITH",
        "MIT WITH AND",
        "MIT WITH exc WITH other",
        "(MIT) WITH exc",
        "MIT Apache-2.0",
        "MIT(Apache-2.0)",
        "MIT & Apache-2.0",
        "MIT,Apache-2.0",
    ],
)
def test_malformed_expressions_raise_syntax_error(bad):
    with pytest.raises(SpdxSyntaxError):
        parse_expression(bad)


@pytest.mark.parametrize("op", ["XOR", "NOT", "AND-OR", "NAND"])
def test_unknown_operator_raises_dedicated_error(op):
    with pytest.raises(UnknownOperatorError):
        parse_expression(f"MIT {op} Apache-2.0")


def test_unknown_operator_error_is_a_syntax_error():
    assert issubclass(UnknownOperatorError, SpdxSyntaxError)


@pytest.mark.parametrize("op", ["and", "or", "with", "And"])
def test_lowercase_operators_are_rejected(op):
    with pytest.raises(SpdxSyntaxError):
        parse_expression(f"MIT {op} Apache-2.0")


def test_non_string_expression_raises_type_error():
    with pytest.raises(TypeError):
        parse_expression(None)  # type: ignore[arg-type]


def test_excessive_nesting_fails_closed():
    deep = "(" * 200 + "MIT" + ")" * 200
    with pytest.raises(SpdxSyntaxError):
        parse_expression(deep)


def test_overlong_expression_fails_closed():
    with pytest.raises(SpdxSyntaxError):
        parse_expression("MIT OR " * 2000 + "MIT")


# --- policy evaluation -----------------------------------------------------


def test_allowlist_pass_and_fail():
    policy = LicensePolicy(allowlist={"MIT", "Apache-2.0"})
    assert evaluate_component("a", "MIT", policy).decision == ALLOW
    decision = evaluate_component("b", "GPL-3.0", policy)
    assert decision.decision == DENY
    assert not decision.passed
    assert "allowlist" in decision.reason


def test_or_with_one_allowed_branch_passes():
    policy = LicensePolicy(allowlist={"MIT"})
    assert evaluate_component("a", "GPL-3.0 OR MIT", policy).passed


def test_and_requires_all_branches_allowed():
    policy = LicensePolicy(allowlist={"MIT"})
    assert evaluate_component("a", "MIT AND Apache-2.0", policy).decision == DENY


def test_denylist_fails_component():
    policy = LicensePolicy(denylist={"SSPL-1.0"})
    decision = evaluate_component("a", "SSPL-1.0", policy)
    assert decision.decision == DENY
    assert "SSPL-1.0" in decision.reason


def test_denylist_is_case_insensitive_and_or_later_aware():
    policy = LicensePolicy(denylist={"sspl-1.0"})
    assert evaluate_component("a", "SSPL-1.0+", policy).decision == DENY


def test_denylist_overrides_allowlist():
    policy = LicensePolicy(allowlist={"MIT", "SSPL-1.0"}, denylist={"SSPL-1.0"})
    assert evaluate_component("a", "SSPL-1.0", policy).decision == DENY
    assert evaluate_component("b", "SSPL-1.0 OR MIT", policy).decision == ALLOW


def test_copyleft_requires_review_by_default():
    policy = LicensePolicy()
    decision = evaluate_component("a", "GPL-3.0", policy)
    assert decision.decision == REVIEW
    assert not decision.passed


def test_copyleft_or_permissive_alternative_is_allowed():
    policy = LicensePolicy(allowlist={"MIT", "GPL-3.0"})
    assert evaluate_component("a", "GPL-3.0 OR MIT", policy).decision == ALLOW


def test_copyleft_review_with_custom_set():
    policy = LicensePolicy(copyleft={"EPL-2.0"})
    assert evaluate_component("a", "EPL-2.0", policy).decision == REVIEW
    assert evaluate_component("b", "GPL-3.0", policy).decision == ALLOW


def test_no_allowlist_permits_unknown_permissive_license():
    assert evaluate_component("a", "BSL-1.0", LicensePolicy()).passed


def test_exception_does_not_change_policy_match():
    policy = LicensePolicy(allowlist={"GPL-3.0"}, copyleft=set())
    assert evaluate_component(
        "a", "GPL-3.0 WITH Classpath-exception-2.0", policy
    ).decision == ALLOW


def test_malformed_expression_is_error_decision():
    decision = evaluate_component("a", "MIT XOR Apache-2.0", LicensePolicy())
    assert decision.decision == ERROR
    assert not decision.passed
    assert "malformed" in decision.reason


@pytest.mark.parametrize("missing", [None, 42, ["MIT"]])
def test_missing_or_non_string_expression_is_error(missing):
    decision = evaluate_component("a", missing, LicensePolicy())
    assert decision.decision == ERROR
    assert not decision.passed


# --- inventory gate --------------------------------------------------------


def test_inventory_all_passing_gate_passes():
    policy = LicensePolicy(allowlist={"MIT", "Apache-2.0"})
    result = evaluate_inventory({"a": "MIT", "b": "Apache-2.0 OR MIT"}, policy)
    assert result.passed
    assert result.failures == ()
    assert [item.name for item in result.decisions] == ["a", "b"]


def test_inventory_reports_per_component_failures():
    policy = LicensePolicy(allowlist={"MIT"}, denylist={"SSPL-1.0"})
    result = evaluate_inventory(
        {
            "ok": "MIT",
            "denied": "SSPL-1.0",
            "unlisted": "Apache-2.0",
            "broken": "MIT AND",
            "copyleft": "GPL-3.0",
        },
        policy,
    )
    assert not result.passed
    decisions = {item.name: item.decision for item in result.decisions}
    assert decisions == {
        "ok": ALLOW,
        "denied": DENY,
        "unlisted": DENY,
        "broken": ERROR,
        "copyleft": DENY,
    }
    assert {item.name for item in result.failures} == {
        "denied",
        "unlisted",
        "broken",
        "copyleft",
    }


def test_inventory_empty_passes():
    assert evaluate_inventory({}, LicensePolicy()).passed


def test_inventory_rejects_non_mapping():
    with pytest.raises(TypeError):
        evaluate_inventory(["MIT"], LicensePolicy())  # type: ignore[arg-type]
