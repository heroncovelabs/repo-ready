"""Unit tests for repo_ready.license_gate_m23_b04."""

from __future__ import annotations

import pytest

from repo_ready.license_gate_m23_b04 import (
    ALLOW,
    DENY,
    REVIEW,
    AndNode,
    LicensePolicy,
    LicenseRef,
    OrNode,
    SPDXSyntaxError,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_spdx_expression,
)

POLICY = LicensePolicy(
    allowlist=("MIT", "Apache-2.0", "BSD-3-Clause"),
    denylist=("SSPL-1.0",),
    copyleft_review=("GPL-3.0", "LGPL-2.1"),
)


# --- parsing -----------------------------------------------------------------


def test_parse_single_identifier():
    assert parse_spdx_expression("MIT") == LicenseRef("MIT")


def test_parse_plus_suffix_and_refs_kept_verbatim():
    assert parse_spdx_expression("GPL-2.0+") == LicenseRef("GPL-2.0+")
    assert parse_spdx_expression("LicenseRef-Internal:x") == LicenseRef("LicenseRef-Internal:x")


def test_and_binds_tighter_than_or():
    node = parse_spdx_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
    assert node == OrNode(
        LicenseRef("MIT"),
        AndNode(LicenseRef("Apache-2.0"), LicenseRef("BSD-3-Clause")),
    )


def test_parentheses_override_precedence():
    node = parse_spdx_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
    assert node == AndNode(
        OrNode(LicenseRef("MIT"), LicenseRef("Apache-2.0")),
        LicenseRef("BSD-3-Clause"),
    )


def test_nested_parentheses():
    node = parse_spdx_expression("((MIT)) OR (Apache-2.0 AND (BSD-3-Clause OR ISC))")
    assert node == OrNode(
        LicenseRef("MIT"),
        AndNode(
            LicenseRef("Apache-2.0"),
            OrNode(LicenseRef("BSD-3-Clause"), LicenseRef("ISC")),
        ),
    )


def test_with_exception_binds_tighter_than_and():
    node = parse_spdx_expression("GPL-2.0 WITH Classpath-exception-2.0 AND MIT")
    assert node == AndNode(
        LicenseRef("GPL-2.0", "Classpath-exception-2.0"),
        LicenseRef("MIT"),
    )


def test_with_inside_parentheses_and_or():
    node = parse_spdx_expression("(GPL-2.0 WITH Bison-exception-2.2) OR MIT")
    assert node == OrNode(LicenseRef("GPL-2.0", "Bison-exception-2.2"), LicenseRef("MIT"))


# --- syntax errors -----------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "(",
        ")",
        "()",
        "(MIT",
        "MIT)",
        "MIT AND",
        "AND MIT",
        "MIT OR",
        "OR MIT",
        "MIT WITH",
        "MIT WITH AND",
        "MIT WITH (BSD)",
        "(MIT) WITH Classpath-exception-2.0",
        "MIT Apache-2.0",
        "-MIT",
        "MIT++",
    ],
)
def test_malformed_expressions_raise(text):
    with pytest.raises(SPDXSyntaxError):
        parse_spdx_expression(text)


@pytest.mark.parametrize("operator", ["XOR", "NOT", "&", "|", "&&", "||"])
def test_unknown_operators_fail_closed(operator):
    with pytest.raises(SPDXSyntaxError):
        parse_spdx_expression(f"MIT {operator} Apache-2.0")


def test_unknown_operator_message_names_operator():
    with pytest.raises(SPDXSyntaxError, match="unknown operator 'XOR'"):
        parse_spdx_expression("MIT XOR Apache-2.0")


@pytest.mark.parametrize("operator", ["and", "or", "with"])
def test_lowercase_operators_rejected(operator):
    with pytest.raises(SPDXSyntaxError, match="unknown operator"):
        parse_spdx_expression(f"MIT {operator} BSD-3-Clause")


def test_non_string_expression_rejected():
    with pytest.raises(SPDXSyntaxError):
        parse_spdx_expression(None)  # type: ignore[arg-type]


def test_excessive_nesting_rejected():
    text = "(" * 200 + "MIT" + ")" * 200
    with pytest.raises(SPDXSyntaxError, match="nested"):
        parse_spdx_expression(text)


# --- expression evaluation ---------------------------------------------------


def test_or_passes_when_one_branch_allowed():
    assert evaluate_expression("GPL-3.0 OR MIT", POLICY) == ALLOW


def test_and_fails_when_one_branch_unlisted():
    assert evaluate_expression("MIT AND WTFPL", POLICY) == DENY


def test_and_with_copyleft_requires_review():
    assert evaluate_expression("MIT AND GPL-3.0", POLICY) == REVIEW


def test_or_prefers_allow_over_review():
    assert evaluate_expression("GPL-3.0 OR MIT", POLICY) == ALLOW


def test_denylist_beats_allowlist():
    policy = LicensePolicy(allowlist=("SSPL-1.0", "MIT"), denylist=("SSPL-1.0",))
    assert evaluate_expression("SSPL-1.0", policy) == DENY
    assert evaluate_expression("SSPL-1.0 OR MIT", policy) == ALLOW


def test_denied_exception_fails_leaf():
    policy = LicensePolicy(allowlist=("GPL-2.0",), denylist=("Bad-exception",), copyleft_review=())
    assert evaluate_expression("GPL-2.0 WITH Bad-exception", policy) == DENY
    assert evaluate_expression("GPL-2.0 WITH Good-exception", policy) == ALLOW


def test_plus_suffix_uses_base_license():
    policy = LicensePolicy(allowlist=(), copyleft_review=("GPL-2.0",))
    assert evaluate_expression("GPL-2.0+", policy) == REVIEW


def test_matching_is_case_insensitive():
    assert evaluate_expression("mit OR apache-2.0", POLICY) == ALLOW


def test_nested_precedence_drives_decision():
    # (GPL-3.0 AND MIT) is review, OR BSD is allow -> allow.
    assert evaluate_expression("(GPL-3.0 AND MIT) OR BSD-3-Clause", POLICY) == ALLOW
    # Same left side but AND on the outside with a denied license -> deny.
    assert evaluate_expression("(GPL-3.0 OR MIT) AND SSPL-1.0", POLICY) == DENY


def test_evaluate_expression_raises_on_syntax_error():
    with pytest.raises(SPDXSyntaxError):
        evaluate_expression("MIT XOR BSD-3-Clause", POLICY)


# --- component and inventory gate -------------------------------------------


def test_component_decision_carries_reasons():
    decision = evaluate_component("left-pad", "SSPL-1.0", POLICY)
    assert decision.name == "left-pad"
    assert decision.decision == DENY
    assert any("denylisted" in reason for reason in decision.reasons)


def test_component_missing_license_is_denied():
    decision = evaluate_component("mystery", None, POLICY)
    assert decision.decision == DENY
    assert decision.expression is None


def test_component_malformed_expression_is_denied():
    decision = evaluate_component("odd", "MIT XOR BSD-3-Clause", POLICY)
    assert decision.decision == DENY
    assert "unknown operator" in decision.reasons[0]


def test_inventory_all_allowed_passes():
    report = evaluate_inventory(
        [
            {"name": "a", "license": "MIT"},
            {"name": "b", "license": "Apache-2.0 OR GPL-3.0"},
        ],
        POLICY,
    )
    assert report.passed is True
    assert [d.decision for d in report.decisions] == [ALLOW, ALLOW]
    assert report.denied == () and report.review == ()


def test_inventory_with_denied_component_fails_and_reports_per_component():
    report = evaluate_inventory(
        [
            {"name": "ok", "license": "MIT"},
            {"name": "bad", "license": "SSPL-1.0"},
            {"name": "cp", "license": "GPL-3.0"},
        ],
        POLICY,
    )
    assert report.passed is False
    assert [(d.name, d.decision) for d in report.decisions] == [
        ("ok", ALLOW),
        ("bad", DENY),
        ("cp", REVIEW),
    ]
    assert [d.name for d in report.denied] == ["bad"]
    assert [d.name for d in report.review] == ["cp"]


def test_inventory_fails_closed_on_missing_and_malformed_entries():
    report = evaluate_inventory(
        [
            {"name": "no-license"},
            {"name": "broken", "license": "MIT OR"},
            {"name": "ok", "license": "MIT"},
        ],
        POLICY,
    )
    assert report.passed is False
    assert [d.decision for d in report.decisions] == [DENY, DENY, ALLOW]


def test_inventory_non_mapping_entry_raises_type_error():
    with pytest.raises(TypeError):
        evaluate_inventory(["MIT"], POLICY)  # type: ignore[list-item]


def test_empty_inventory_passes_with_no_decisions():
    report = evaluate_inventory([], POLICY)
    assert report.passed is True
    assert report.decisions == ()


def test_default_policy_used_when_none_given():
    report = evaluate_inventory([{"name": "x", "license": "MIT"}])
    assert report.passed is True
    assert evaluate_expression("GPL-3.0") == REVIEW
    assert evaluate_expression("WTFPL") == DENY
