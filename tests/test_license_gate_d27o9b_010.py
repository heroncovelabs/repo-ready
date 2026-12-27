import pytest

from repo_ready.license_gate_d27o9b_010 import (
    And,
    Component,
    DecisionStatus,
    LicensePolicy,
    LicenseTerm,
    Or,
    SPDXExpressionError,
    evaluate_expression,
    evaluate_inventory,
    parse_spdx_expression,
)

def test_precedence_and_nested_parentheses() -> None:
    policy = LicensePolicy(allowlist={"MIT", "BSD-3-Clause"}, denylist={"GPL-3.0-only"})
    source = "MIT OR Apache-2.0 AND (BSD-3-Clause OR (MPL-2.0 AND GPL-3.0-only))"

    assert parse_spdx_expression(source) == Or((
        LicenseTerm("MIT"),
        And((
            LicenseTerm("Apache-2.0"),
            Or((
                LicenseTerm("BSD-3-Clause"),
                And((LicenseTerm("MPL-2.0"), LicenseTerm("GPL-3.0-only"))),
            )),
        )),
    ))
    assert evaluate_expression(source, policy).passed
    assert not evaluate_expression(
        "(MIT OR Apache-2.0) AND (BSD-3-Clause AND (MPL-2.0 OR GPL-3.0-only))",
        policy,
    ).passed

def test_with_binds_before_and_and_requires_an_exact_allow_entry() -> None:
    pair = "Apache-2.0 WITH LLVM-exception"
    assert parse_spdx_expression(f"{pair} AND MIT") == And((
        LicenseTerm("Apache-2.0", exception="LLVM-exception"),
        LicenseTerm("MIT"),
    ))

    bare_policy = LicensePolicy(allowlist={"Apache-2.0", "LLVM-exception", "MIT"})
    pair_policy = LicensePolicy(allowlist={"apache-2.0 WITH llvm-exception", "MIT"})
    assert not evaluate_expression(pair, bare_policy).passed
    assert evaluate_expression(f"{pair}\tAND\nMIT", pair_policy).passed

def test_with_does_not_override_base_denial_or_review() -> None:
    pair = "GPL-2.0+ WITH Classpath-exception-2.0"
    assert parse_spdx_expression(pair) == LicenseTerm(
        "GPL-2.0", or_later=True, exception="Classpath-exception-2.0"
    )
    policy = LicensePolicy(allowlist={pair}, copyleft_review={"GPL-2.0"})
    assert evaluate_expression(pair, policy).status == DecisionStatus.REVIEW

    policy = LicensePolicy(
        allowlist={pair}, denylist={"GPL-2.0+"}, copyleft_review={"GPL-2.0"}
    )
    assert evaluate_expression(pair, policy).status == DecisionStatus.DENIED

def test_exception_specific_denial_does_not_deny_bare_license() -> None:
    pair = "Apache-2.0 WITH LLVM-exception"
    policy = LicensePolicy(allowlist={"Apache-2.0", pair}, denylist={pair})
    assert evaluate_expression("Apache-2.0", policy).passed
    assert evaluate_expression(pair, policy).status == DecisionStatus.DENIED

def test_inventory_reports_allowed_review_and_denied_components_in_order() -> None:
    policy = LicensePolicy(
        allowlist={"MIT", "MPL-2.0", "GPL-3.0-only"},
        denylist={"GPL-3.0-only"},
        copyleft_review={"MPL-2.0"},
    )
    components = [
        Component("optional-copyleft", "MPL-2.0 OR MIT"),
        Component("required-copyleft", "MIT AND MPL-2.0"),
        Component("blocked", "GPL-3.0-only"),
        Component("unlisted", "BSD-3-Clause"),
    ]
    result = evaluate_inventory(iter(components), policy)

    assert not result.passed
    assert [item.component for item in result.decisions] == components
    assert [item.status for item in result.decisions] == [
        DecisionStatus.ALLOWED,
        DecisionStatus.REVIEW,
        DecisionStatus.DENIED,
        DecisionStatus.DENIED,
    ]
    assert "MIT" in result.decisions[0].reason
    assert "copyleft review" in result.decisions[1].reason
    assert "denylist" in result.decisions[2].reason
    assert "not on the allowlist" in result.decisions[3].reason
    assert evaluate_inventory(components[:1], policy).passed
    assert not evaluate_inventory(components[1:2], policy).passed
    assert evaluate_inventory([], policy).passed

def test_and_and_or_select_appropriate_decision() -> None:
    policy = LicensePolicy(
        allowlist={"MIT"},
        denylist={"AGPL-3.0-only"},
        copyleft_review={"MPL-2.0"},
    )
    assert evaluate_expression("AGPL-3.0-only OR MIT", policy).passed
    assert evaluate_expression(
        "AGPL-3.0-only OR MPL-2.0", policy
    ).status == DecisionStatus.REVIEW
    assert evaluate_expression(
        "AGPL-3.0-only AND MPL-2.0", policy
    ).status == DecisionStatus.DENIED

def test_license_references_and_unapproved_terms() -> None:
    local = "LicenseRef-Internal"
    qualified = "DocumentRef-Vendor:LicenseRef-Commercial"
    policy = LicensePolicy(allowlist={local, qualified})
    assert evaluate_expression(f"{local} AND {qualified}", policy).passed
    assert not evaluate_expression("LicenseRef-Unlisted", policy).passed
    assert not evaluate_expression("MIT+", LicensePolicy(allowlist={"MIT"})).passed
    assert evaluate_expression("MIT+", LicensePolicy(allowlist={"MIT+"})).passed

@pytest.mark.parametrize(
    "source",
    [
        "",
        " \t\n",
        "MIT XOR Apache-2.0",
        "MIT && Apache-2.0",
        "MIT or Apache-2.0",
        "MIT Apache-2.0",
        "MIT OR",
        "AND MIT",
        "MIT OR OR Apache-2.0",
        "()",
        "(MIT",
        "MIT)",
        "MIT AND(Apache-2.0)",
        "(MIT)OR Apache-2.0",
        "(MIT OR Apache-2.0) WITH LLVM-exception",
        "MIT WITH",
        "MIT WITH LLVM-exception WITH LLVM-exception",
        "MIT WITH (LLVM-exception)",
        "MIT WITH LLVM-exception+",
        "MIT +",
        "MIT++",
        "LicenseRef-Internal+",
        "DocumentRef-Vendor:MIT",
        "LicenseRef-",
        "MIT / Apache-2.0",
        "NONE",
        "NOASSERTION",
    ],
)
def test_malformed_expressions_raise_dedicated_error(source: str) -> None:
    with pytest.raises(SPDXExpressionError, match="column"):
        evaluate_expression(source, LicensePolicy(allowlist={"MIT", "Apache-2.0"}))

def test_inventory_cannot_pass_with_a_malformed_or_branch() -> None:
    policy = LicensePolicy(allowlist={"MIT"})
    components = [
        Component("valid", "MIT"),
        Component("broken-dependency", "MIT OR (Apache-2.0 XOR BSD-3-Clause)"),
    ]
    with pytest.raises(SPDXExpressionError, match="broken-dependency"):
        evaluate_inventory(components, policy)

def test_excessive_nesting_raises_dedicated_error() -> None:
    with pytest.raises(SPDXExpressionError, match="nested too deeply"):
        parse_spdx_expression("(" * 1000 + "MIT" + ")" * 1000)

def test_policy_rejects_compound_entries() -> None:
    with pytest.raises(ValueError, match="individual license terms"):
        LicensePolicy(denylist={"MIT OR Apache-2.0"})
