import pytest

from repo_ready.license_gate_m23_a04 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicensePolicy,
    Or,
    SPDXSyntaxError,
    UnknownOperatorError,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    gate_passes,
    is_copyleft,
    license_ids,
    parse_spdx,
)


# --- parsing and precedence -------------------------------------------------

def test_simple_license_parses():
    assert parse_spdx("MIT") == License("MIT")


def test_and_binds_tighter_than_or():
    node = parse_spdx("A OR B AND C")
    assert node == Or(License("A"), And(License("B"), License("C")))


def test_parentheses_override_precedence():
    node = parse_spdx("(A OR B) AND C")
    assert node == And(Or(License("A"), License("B")), License("C"))


def test_nested_parentheses_and_or_chain():
    node = parse_spdx("A AND (B OR (C AND D)) OR E")
    assert node == Or(
        And(License("A"), Or(License("B"), And(License("C"), License("D")))),
        License("E"),
    )
    assert license_ids(node) == ["A", "B", "C", "D", "E"]


def test_and_and_or_are_left_associative():
    assert parse_spdx("A AND B AND C") == And(And(License("A"), License("B")), License("C"))
    assert parse_spdx("A OR B OR C") == Or(Or(License("A"), License("B")), License("C"))


def test_with_exception_binds_to_single_license():
    node = parse_spdx("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
    assert node == Or(
        License("GPL-2.0-only", exception="Classpath-exception-2.0"),
        License("MIT"),
    )


def test_or_later_plus_suffix():
    assert parse_spdx("GPL-2.0+") == License("GPL-2.0", or_later=True)


def test_with_exception_and_plus_in_parentheses():
    node = parse_spdx("(GPL-3.0+ WITH GCC-exception-3.1) AND MIT")
    assert node == And(
        License("GPL-3.0", exception="GCC-exception-3.1", or_later=True),
        License("MIT"),
    )


def test_whitespace_is_flexible():
    assert parse_spdx("  (MIT\tAND   Apache-2.0)  ") == And(
        License("MIT"), License("Apache-2.0")
    )


# --- evaluation ---------------------------------------------------------------

def test_evaluate_and_or_semantics():
    allowed = {"MIT"}.__contains__
    assert evaluate_expression("MIT OR GPL-2.0", allowed) is True
    assert evaluate_expression("MIT AND GPL-2.0", allowed) is False
    assert evaluate_expression("(MIT AND GPL-2.0) OR MIT", allowed) is True


def test_evaluate_accepts_parsed_node():
    node = parse_spdx("A AND B")
    assert evaluate_expression(node, lambda _: True) is True


# --- syntax errors ------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "MIT AND",
        "AND MIT",
        "MIT OR",
        "OR MIT",
        "(MIT",
        "MIT)",
        "()",
        "(MIT) WITH Classpath-exception-2.0",
        "MIT WITH",
        "MIT WITH AND",
        "MIT WITH Classpath-exception-2.0+",
        "MIT++",
        "MIT&Apache",
        "MIT AND (APACHE",
        "MIT OR OR APACHE",
    ],
)
def test_malformed_expressions_raise(text):
    with pytest.raises(SPDXSyntaxError):
        parse_spdx(text)


@pytest.mark.parametrize(
    "text",
    ["MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT NOT Apache-2.0", "MIT or GPL-2.0"],
)
def test_unknown_operator_raises_dedicated_error(text):
    with pytest.raises(UnknownOperatorError):
        parse_spdx(text)


def test_unknown_operator_error_is_a_syntax_error():
    assert issubclass(UnknownOperatorError, SPDXSyntaxError)


@pytest.mark.parametrize("value", [None, 123, ["MIT"]])
def test_non_string_expression_fails_closed(value):
    with pytest.raises(SPDXSyntaxError):
        parse_spdx(value)


# --- copyleft detection -------------------------------------------------------

@pytest.mark.parametrize("lid", ["GPL-2.0", "lgpl-2.1", "AGPL-3.0", "MPL-2.0", "EPL-2.0"])
def test_copyleft_families_detected(lid):
    assert is_copyleft(lid) is True


@pytest.mark.parametrize("lid", ["MIT", "Apache-2.0", "BSD-3-Clause", "ISC"])
def test_permissive_not_copyleft(lid):
    assert is_copyleft(lid) is False


# --- policy gate --------------------------------------------------------------

def _component(name, lic, version="1.0"):
    return {"name": name, "version": version, "license": lic}


def test_allowlist_pass_and_fail():
    policy = LicensePolicy(allow=["MIT", "Apache-2.0"])
    assert evaluate_component(_component("a", "MIT"), policy).decision == ALLOW
    assert evaluate_component(_component("b", "GPL-2.0"), policy).decision == DENY


def test_allowlist_or_needs_one_allowed_choice():
    policy = LicensePolicy(allow=["MIT"])
    assert evaluate_component(_component("a", "GPL-2.0 OR MIT"), policy).decision == ALLOW
    assert evaluate_component(_component("b", "GPL-2.0 AND MIT"), policy).decision == DENY


def test_denylist_pass_and_fail():
    policy = LicensePolicy(deny=["GPL-3.0"])
    assert evaluate_component(_component("a", "MIT"), policy).decision == ALLOW
    assert evaluate_component(_component("b", "GPL-3.0"), policy).decision == DENY


def test_denylist_or_choice_avoids_denied_license():
    policy = LicensePolicy(deny=["GPL-3.0"])
    assert evaluate_component(_component("a", "GPL-3.0 OR MIT"), policy).decision == ALLOW
    assert evaluate_component(_component("b", "GPL-3.0 AND MIT"), policy).decision == DENY


def test_identifiers_match_case_insensitively():
    policy = LicensePolicy(allow=["mit"], deny=["gpl-3.0"])
    assert evaluate_component(_component("a", "MIT"), policy).decision == ALLOW
    assert evaluate_component(_component("b", "GPL-3.0"), policy).decision == DENY


def test_copyleft_review():
    policy = LicensePolicy(review_copyleft=True)
    decision = evaluate_component(_component("a", "LGPL-2.1"), policy)
    assert decision.decision == REVIEW
    assert "requires review" in decision.reason


def test_copyleft_or_with_permissive_choice_does_not_need_review():
    policy = LicensePolicy(review_copyleft=True)
    assert evaluate_component(_component("a", "GPL-2.0 OR MIT"), policy).decision == ALLOW
    assert evaluate_component(_component("b", "GPL-2.0 AND MIT"), policy).decision == REVIEW


def test_copyleft_not_reviewed_when_disabled():
    assert evaluate_component(_component("a", "GPL-2.0"), LicensePolicy()).decision == ALLOW


def test_missing_license_is_denied():
    policy = LicensePolicy()
    assert evaluate_component(_component("a", None), policy).decision == DENY
    assert evaluate_component(_component("b", "   "), policy).decision == DENY


def test_decision_carries_component_fields_and_reason():
    decision = evaluate_component(_component("pkg", "MIT", version="2.3"), LicensePolicy())
    assert decision.name == "pkg"
    assert decision.version == "2.3"
    assert decision.expression == "MIT"
    assert decision.reason


def test_inventory_returns_per_component_decisions_in_order():
    policy = LicensePolicy(allow=["MIT"], deny=["AGPL-3.0"], review_copyleft=True)
    inventory = [
        _component("a", "MIT"),
        _component("b", "AGPL-3.0"),
        _component("c", "LGPL-2.1"),
        _component("d", None),
    ]
    decisions = evaluate_inventory(inventory, policy)
    assert [(d.name, d.decision) for d in decisions] == [
        ("a", ALLOW),
        ("b", DENY),
        ("c", DENY),
        ("d", DENY),
    ]
    assert gate_passes(decisions) is False


def test_gate_passes_when_all_allowed():
    decisions = evaluate_inventory([_component("a", "MIT")], LicensePolicy(allow=["MIT"]))
    assert gate_passes(decisions) is True
    assert gate_passes([]) is True


def test_gate_fails_on_review():
    decisions = evaluate_inventory([_component("a", "EPL-2.0")], LicensePolicy(review_copyleft=True))
    assert gate_passes(decisions) is False


def test_malformed_expression_in_inventory_raises():
    with pytest.raises(UnknownOperatorError):
        evaluate_inventory([_component("a", "MIT XOR Apache-2.0")], LicensePolicy())
    with pytest.raises(SPDXSyntaxError):
        evaluate_component(_component("a", "(MIT"), LicensePolicy())
