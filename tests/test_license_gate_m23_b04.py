import pytest

from repo_ready.license_gate_m23_b04 import (
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    check_license_policy,
    evaluate_inventory,
    evaluate_spdx_expression,
    parse_spdx_expression,
)

def test_and_has_higher_precedence_than_or():
    tree = parse_spdx_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
    assert tree == Or(
        License("MIT"),
        And(License("Apache-2.0"), License("BSD-3-Clause")),
    )
    assert evaluate_spdx_expression(
        "MIT OR Apache-2.0 AND BSD-3-Clause",
        {"Apache-2.0", "BSD-3-Clause"},
    )

def test_nested_parentheses_change_precedence():
    assert evaluate_spdx_expression(
        "(MIT OR Apache-2.0) AND GPL-3.0-only",
        {"Apache-2.0", "GPL-3.0-only"},
    )
    assert not evaluate_spdx_expression(
        "MIT OR (Apache-2.0 AND GPL-3.0-only)",
        {"Apache-2.0"},
    )

def test_with_exception_is_parsed_and_evaluated():
    assert parse_spdx_expression("GPL-2.0-only WITH Classpath-exception-2.0") == License(
        "GPL-2.0-only", "Classpath-exception-2.0"
    )
    assert evaluate_spdx_expression(
        "GPL-2.0-only WITH Classpath-exception-2.0",
        {"GPL-2.0-only"},
        {"Classpath-exception-2.0"},
    )
    assert not evaluate_spdx_expression(
        "GPL-2.0-only WITH Classpath-exception-2.0",
        {"GPL-2.0-only"},
    )

def test_inventory_policy_pass_and_fail_decisions():
    policy = LicensePolicy(
        allowlist={"MIT", "Apache-2.0"},
        denylist={"AGPL-3.0-only"},
        copyleft_review={"GPL-3.0-only"},
    )
    report = evaluate_inventory(
        [
            {"name": "good", "license": "MIT OR Apache-2.0"},
            {"name": "denied", "license": "AGPL-3.0-only"},
            {"name": "review", "license": "GPL-3.0-only"},
            {"name": "unknown", "license": "BSD-3-Clause"},
        ],
        policy,
    )

    assert not report.passed
    assert [decision.allowed for decision in report.decisions] == [
        True,
        False,
        False,
        False,
    ]
    assert "denied" in report.decisions[1].reason
    assert "review" in report.decisions[2].reason

def test_malformed_expression_fails_closed():
    with pytest.raises(LicenseExpressionError):
        parse_spdx_expression("MIT AND (Apache-2.0")

    report = check_license_policy(
        [{"name": "broken", "license": "MIT UNKNOWN Apache-2.0"}],
        allowlist={"MIT", "Apache-2.0"},
    )
    assert not report.passed
    assert not report.decisions[0].allowed
    assert "invalid expression" in report.decisions[0].reason

def test_unknown_operator_is_rejected():
    with pytest.raises(LicenseExpressionError):
        parse_spdx_expression("MIT XOR Apache-2.0")
