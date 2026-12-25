import pytest

from repo_ready.license_gate_d24e1_340 import (
    ALLOW,
    DENY,
    REVIEW,
    Compound,
    Component,
    License,
    LicensePolicy,
    SPDXSyntaxError,
    SPDXUnknownOperatorError,
    evaluate_expression,
    gate,
    license_ids,
    parse_spdx_expression,
)

POLICY = LicensePolicy(
    allowlist=("MIT", "Apache-2.0", "BSD-3-Clause"),
    denylist=("SSPL-1.0", "Commons-Clause"),
)


def test_simple_license():
    assert parse_spdx_expression("MIT") == License("MIT")


def test_with_exception_binds_to_license():
    node = parse_spdx_expression("GPL-2.0-only WITH Classpath-exception-2.0")
    assert node == License("GPL-2.0-only", "Classpath-exception-2.0")


def test_and_binds_tighter_than_or():
    node = parse_spdx_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
    assert node == Compound(
        "OR",
        License("MIT"),
        Compound("AND", License("Apache-2.0"), License("BSD-3-Clause")),
    )


def test_parentheses_override_precedence():
    node = parse_spdx_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
    assert node == Compound(
        "AND",
        Compound("OR", License("MIT"), License("Apache-2.0")),
        License("BSD-3-Clause"),
    )


def test_nested_parentheses_and_with_inside_group():
    node = parse_spdx_expression("((MIT) AND (GPL-2.0-only WITH Classpath-exception-2.0 OR BSD-3-Clause))")
    assert license_ids(node) == ["MIT", "GPL-2.0-only", "BSD-3-Clause"]
    assert node.op == "AND"
    assert node.right.op == "OR"
    assert node.right.left == License("GPL-2.0-only", "Classpath-exception-2.0")


def test_license_ids_in_source_order():
    node = parse_spdx_expression("A-1 OR (B-2 AND C-3 WITH X)")
    assert license_ids(node) == ["A-1", "B-2", "C-3"]


def test_with_on_group_is_rejected():
    # WITH applies only to a simple license identifier, not to a group.
    with pytest.raises(SPDXSyntaxError):
        parse_spdx_expression("(B-2 AND C-3) WITH X")


def test_policy_allows_simple_allowlisted_license():
    assert evaluate_expression("MIT", POLICY) == ALLOW


def test_policy_is_case_insensitive():
    assert evaluate_expression("mit", POLICY) == ALLOW


def test_policy_denies_unlisted_license_fail_closed():
    assert evaluate_expression("WTFPL", POLICY) == DENY


def test_policy_denylist_wins():
    assert evaluate_expression("SSPL-1.0 OR MIT", POLICY) == ALLOW
    assert evaluate_expression("SSPL-1.0 AND MIT", POLICY) == DENY


def test_denylisted_exception_denies():
    policy = LicensePolicy(allowlist=("GPL-2.0-only",), denylist=("Commons-Clause",))
    assert evaluate_expression("GPL-2.0-only WITH Commons-Clause", policy) == DENY


def test_copyleft_requires_review():
    assert evaluate_expression("GPL-3.0-only", POLICY) == REVIEW
    assert evaluate_expression("GPL-3.0-only AND MIT", POLICY) == REVIEW
    assert evaluate_expression("GPL-3.0-only OR MIT", POLICY) == ALLOW
    assert evaluate_expression("GPL-3.0-only OR WTFPL", POLICY) == REVIEW
    assert evaluate_expression("GPL-3.0-only AND WTFPL", POLICY) == DENY


def test_precedence_in_evaluation():
    # MIT OR (GPL AND WTFPL): the OR branch is allowed through MIT.
    assert evaluate_expression("MIT OR GPL-3.0-only AND WTFPL", POLICY) == ALLOW
    # (MIT OR GPL) AND WTFPL: AND with a denied branch is denied.
    assert evaluate_expression("(MIT OR GPL-3.0-only) AND WTFPL", POLICY) == DENY


def test_custom_copyleft_list():
    policy = LicensePolicy(allowlist=("MIT",), copyleft=())
    assert evaluate_expression("GPL-3.0-only", policy) == DENY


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
        "(MIT AND) ",
        "MIT WITH",
        "MIT WITH AND",
        "MIT AND AND Apache-2.0",
        "MIT && Apache-2.0",
        "MIT,Apache-2.0",
        "MIT WITH Foo WITH Bar",
        "MIT and Apache-2.0",
    ],
)
def test_syntax_errors(text):
    with pytest.raises(SPDXSyntaxError):
        parse_spdx_expression(text)


@pytest.mark.parametrize("text", ["MIT XOR Apache-2.0", "MIT NOT Apache-2.0", "NOT MIT"])
def test_unknown_operator_error(text):
    with pytest.raises(SPDXUnknownOperatorError):
        parse_spdx_expression(text)


def test_unknown_operator_is_a_syntax_error_subclass():
    assert issubclass(SPDXUnknownOperatorError, SPDXSyntaxError)


def test_non_string_expression_rejected():
    with pytest.raises(SPDXSyntaxError):
        parse_spdx_expression(None)


def test_excessive_nesting_rejected():
    text = "(" * 100 + "MIT" + ")" * 100
    with pytest.raises(SPDXSyntaxError):
        parse_spdx_expression(text)


def test_gate_passes_when_all_allowed():
    result = gate(
        [Component("a", "MIT"), Component("b", "Apache-2.0 OR GPL-3.0-only")],
        POLICY,
    )
    assert result.passed is True
    assert result.violations == ()
    assert [d.decision for d in result.decisions] == [ALLOW, ALLOW]


def test_gate_fails_with_per_component_decisions():
    result = gate(
        [
            Component("ok", "MIT"),
            Component("copyleft", "GPL-3.0-only"),
            Component("bad", "SSPL-1.0"),
        ],
        POLICY,
    )
    assert result.passed is False
    decisions = {d.name: d.decision for d in result.decisions}
    assert decisions == {"ok": ALLOW, "copyleft": REVIEW, "bad": DENY}
    assert [d.name for d in result.violations] == ["copyleft", "bad"]


def test_gate_empty_inventory_passes():
    result = gate([], POLICY)
    assert result.passed is True
    assert result.decisions == ()


def test_gate_malformed_component_raises():
    with pytest.raises(SPDXSyntaxError):
        gate([Component("broken", "MIT AND")], POLICY)
