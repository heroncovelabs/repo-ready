import pytest

from repo_ready.license_gate_d27o10c_208 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    check_license_policy,
    evaluate_expression,
    evaluate_inventory,
    parse_spdx_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause"}),
    denylist=frozenset({"SSPL-1.0"}),
)


def _status(expr):
    return evaluate_expression(expr, POLICY.license_status)


# --- parsing -------------------------------------------------------------


def test_single_license_parses_to_leaf():
    assert parse_spdx_expression("MIT") == License("MIT")


def test_and_binds_tighter_than_or():
    node = parse_spdx_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
    assert node == Or(
        License("MIT"),
        And(License("Apache-2.0"), License("BSD-3-Clause")),
    )


def test_parentheses_override_precedence():
    node = parse_spdx_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
    assert node == And(
        Or(License("MIT"), License("Apache-2.0")),
        License("BSD-3-Clause"),
    )


def test_nested_parentheses():
    node = parse_spdx_expression("((MIT)) OR (Apache-2.0 AND (BSD-3-Clause OR ISC))")
    assert node == Or(
        License("MIT"),
        And(License("Apache-2.0"), Or(License("BSD-3-Clause"), License("ISC"))),
    )


def test_and_and_or_chains_are_left_associative():
    assert parse_spdx_expression("A OR B OR C") == Or(Or(License("A"), License("B")), License("C"))
    assert parse_spdx_expression("A AND B AND C") == And(And(License("A"), License("B")), License("C"))


def test_with_exception_binds_to_single_license():
    node = parse_spdx_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
    assert node == Or(
        License("GPL-2.0-only", exception="Classpath-exception-2.0"),
        License("MIT"),
    )


def test_with_inside_parentheses():
    node = parse_spdx_expression("(GPL-2.0-only WITH GCC-exception-3.1) AND MIT")
    assert node == And(License("GPL-2.0-only", exception="GCC-exception-3.1"), License("MIT"))


def test_or_later_suffix_is_kept():
    assert parse_spdx_expression("GPL-2.0+") == License("GPL-2.0", or_later=True)


def test_whitespace_is_insignificant():
    assert parse_spdx_expression("  MIT\tOR\nApache-2.0  ") == parse_spdx_expression("MIT OR Apache-2.0")


def test_license_str_round_trip_text():
    assert str(License("GPL-2.0", True, "GCC-exception-3.1")) == "GPL-2.0+ WITH GCC-exception-3.1"


# --- syntax errors (fail-closed) -------------------------------------------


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
        "MIT WITH",
        "MIT WITH WITH",
        "MIT WITH GCC-exception-3.1 WITH X",
        "(MIT) WITH GCC-exception-3.1",
        "MIT MIT",
        "MIT++",
        "MIT,Apache-2.0",
        "MIT AND (BSD-3-Clause",
    ],
)
def test_malformed_expressions_raise(text):
    with pytest.raises(LicenseExpressionError):
        parse_spdx_expression(text)


@pytest.mark.parametrize("text", ["MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT NOT BSD-3-Clause"])
def test_unknown_operator_raises_dedicated_error(text):
    with pytest.raises(LicenseExpressionError, match="unknown operator"):
        parse_spdx_expression(text)


def test_non_string_expression_raises():
    with pytest.raises(LicenseExpressionError):
        parse_spdx_expression(None)  # type: ignore[arg-type]


def test_error_is_value_error_subclass():
    assert issubclass(LicenseExpressionError, ValueError)


# --- evaluation -----------------------------------------------------------


def test_leaf_statuses():
    assert _status("MIT") == ALLOW
    assert _status("SSPL-1.0") == DENY
    assert _status("Proprietary-X") == DENY
    assert _status("GPL-3.0-only") == REVIEW


def test_or_picks_best_and_takes_worst():
    assert _status("MIT OR SSPL-1.0") == ALLOW
    assert _status("MIT AND SSPL-1.0") == DENY
    assert _status("MIT AND GPL-3.0-only") == REVIEW
    assert _status("GPL-3.0-only OR SSPL-1.0") == REVIEW


def test_nested_precedence_evaluation():
    # SSPL OR (MIT AND GPL) -> max(deny, min(allow, review)) -> review
    assert _status("SSPL-1.0 OR MIT AND GPL-3.0-only") == REVIEW
    # (SSPL OR MIT) AND GPL -> min(allow, review) -> review
    assert _status("(SSPL-1.0 OR MIT) AND GPL-3.0-only") == REVIEW
    # (SSPL OR MIT) AND SSPL -> deny
    assert _status("(SSPL-1.0 OR MIT) AND SSPL-1.0") == DENY


def test_with_exception_keeps_identifier_policy():
    assert _status("GPL-2.0-only WITH Classpath-exception-2.0") == REVIEW
    assert _status("MIT WITH Classpath-exception-2.0") == ALLOW


def test_policy_matching_is_case_insensitive():
    assert _status("mit") == ALLOW
    assert _status("sspl-1.0") == DENY


def test_explicit_allowlist_overrides_copyleft_review():
    policy = LicensePolicy(allowlist=frozenset({"LGPL-2.1-only"}))
    assert evaluate_expression("LGPL-2.1-only", policy.license_status) == ALLOW


def test_denylist_beats_allowlist():
    policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"MIT"}))
    assert evaluate_expression("MIT", policy.license_status) == DENY


def test_extra_copyleft_ids_require_review():
    policy = LicensePolicy(allowlist=frozenset({"MIT"}), copyleft_ids=frozenset({"Custom-Copyleft"}))
    assert evaluate_expression("Custom-Copyleft", policy.license_status) == REVIEW


def test_evaluate_expression_rejects_unknown_status():
    with pytest.raises(ValueError):
        evaluate_expression("MIT", lambda _lic: "maybe")


def test_evaluate_expression_accepts_node():
    assert evaluate_expression(parse_spdx_expression("MIT"), POLICY.license_status) == ALLOW


# --- inventory policy gate ---------------------------------------------------


def test_inventory_per_component_decisions_and_pass():
    report = check_license_policy(
        [
            {"name": "requests", "version": "2.0", "license": "Apache-2.0 OR MIT"},
            {"name": "click", "license": "BSD-3-Clause"},
        ],
        POLICY,
    )
    assert report.passed is True
    assert report.failures == ()
    first, second = report.decisions
    assert (first.name, first.version, first.status) == ("requests", "2.0", ALLOW)
    assert first.passed is True
    assert (second.name, second.version, second.status) == ("click", None, ALLOW)


def test_inventory_fails_on_denylisted_component():
    report = check_license_policy(
        [{"name": "ok", "license": "MIT"}, {"name": "bad", "license": "SSPL-1.0"}],
        POLICY,
    )
    assert report.passed is False
    assert [d.name for d in report.failures] == ["bad"]
    assert report.failures[0].status == DENY
    assert "SSPL-1.0: deny" in report.failures[0].reason


def test_inventory_flags_copyleft_for_review():
    decisions = evaluate_inventory([{"name": "gplpkg", "license": "GPL-3.0-only"}], POLICY)
    assert decisions[0].status == REVIEW
    assert decisions[0].passed is False
    assert check_license_policy([{"name": "gplpkg", "license": "GPL-3.0-only"}], POLICY).passed is False


def test_unlisted_license_fails_closed():
    decisions = evaluate_inventory([{"name": "x", "license": "Proprietary"}], POLICY)
    assert decisions[0].status == DENY
    assert decisions[0].reason == "Proprietary: deny"


@pytest.mark.parametrize("license_value", [None, "", "   "])
def test_missing_license_is_denied(license_value):
    decisions = evaluate_inventory([{"name": "x", "license": license_value}], POLICY)
    assert decisions[0].status == DENY
    assert decisions[0].license is None
    assert decisions[0].reason == "missing license"


def test_missing_license_key_is_denied():
    decisions = evaluate_inventory([{"name": "x"}], POLICY)
    assert decisions[0].status == DENY


def test_malformed_component_expression_raises():
    with pytest.raises(LicenseExpressionError):
        evaluate_inventory([{"name": "x", "license": "MIT XOR Apache-2.0"}], POLICY)


def test_empty_inventory_passes():
    report = check_license_policy([], POLICY)
    assert report.passed is True
    assert report.decisions == ()


def test_component_must_be_mapping():
    with pytest.raises(TypeError):
        evaluate_inventory(["MIT"], POLICY)


@pytest.mark.parametrize("component", [{"license": "MIT"}, {"name": "", "license": "MIT"}, {"name": 3}])
def test_component_requires_name(component):
    with pytest.raises(ValueError):
        evaluate_inventory([component], POLICY)


def test_default_policy_denies_everything_fail_closed():
    report = check_license_policy([{"name": "x", "license": "MIT"}], LicensePolicy())
    assert report.passed is False
