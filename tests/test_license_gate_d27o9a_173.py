import pytest

from repo_ready.license_gate_d27o9a_173 import (
    FAIL,
    PASS,
    REVIEW,
    And,
    License,
    LicensePolicy,
    Or,
    SPDXParseError,
    check_components,
    evaluate_component,
    evaluate_inventory,
    evaluate_spdx,
    parse_spdx,
)


def _ids(text):
    return evaluate_spdx(text, lambda i, e: True)


def _only(*allowed):
    allowed = {a.casefold() for a in allowed}
    return lambda i, e: i.casefold() in allowed


# --- parsing and precedence -------------------------------------------------


def test_single_license_parses_to_leaf():
    assert parse_spdx("MIT") == License("MIT")


def test_and_binds_tighter_than_or():
    node = parse_spdx("MIT OR Apache-2.0 AND BSD-3-Clause")
    assert node == Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause")))


def test_and_binds_tighter_on_left_side_too():
    node = parse_spdx("MIT AND Apache-2.0 OR BSD-3-Clause")
    assert node == Or(And(License("MIT"), License("Apache-2.0")), License("BSD-3-Clause"))


def test_parentheses_override_precedence():
    node = parse_spdx("(MIT OR Apache-2.0) AND BSD-3-Clause")
    assert node == And(Or(License("MIT"), License("Apache-2.0")), License("BSD-3-Clause"))


def test_nested_parentheses():
    node = parse_spdx("((MIT))")
    assert node == License("MIT")
    node = parse_spdx("MIT AND (BSD-3-Clause OR (ISC AND Zlib))")
    assert node == And(
        License("MIT"),
        Or(License("BSD-3-Clause"), And(License("ISC"), License("Zlib"))),
    )


def test_and_or_chains_are_left_associative():
    assert parse_spdx("A OR B OR C") == Or(Or(License("A"), License("B")), License("C"))
    assert parse_spdx("A AND B AND C") == And(And(License("A"), License("B")), License("C"))


def test_with_exception_attaches_to_single_license():
    node = parse_spdx("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
    assert node == Or(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))


def test_with_inside_parentheses_and_and():
    node = parse_spdx("(GPL-2.0-only WITH GCC-exception-3.1) AND MIT")
    assert node == And(License("GPL-2.0-only", "GCC-exception-3.1"), License("MIT"))


def test_or_later_plus_and_licenseref_identifiers():
    assert parse_spdx("GPL-2.0+") == License("GPL-2.0+")
    assert parse_spdx("LicenseRef-Acme-1.0 OR MIT") == Or(
        License("LicenseRef-Acme-1.0"), License("MIT")
    )


def test_whitespace_is_tolerated():
    assert parse_spdx("  ( MIT\tOR\nISC )  ") == Or(License("MIT"), License("ISC"))


# --- evaluation ---------------------------------------------------------------


def test_evaluate_and_requires_both():
    assert evaluate_spdx("MIT AND ISC", _only("MIT", "ISC")) is True
    assert evaluate_spdx("MIT AND ISC", _only("MIT")) is False


def test_evaluate_or_requires_either():
    assert evaluate_spdx("MIT OR ISC", _only("ISC")) is True
    assert evaluate_spdx("MIT OR ISC", _only("GPL-3.0-only")) is False


def test_evaluate_nested_precedence_truth_table():
    # MIT OR (Apache AND BSD) -- Apache alone is not enough
    expr = "MIT OR Apache-2.0 AND BSD-3-Clause"
    assert evaluate_spdx(expr, _only("MIT")) is True
    assert evaluate_spdx(expr, _only("Apache-2.0")) is False
    assert evaluate_spdx(expr, _only("Apache-2.0", "BSD-3-Clause")) is True
    # (MIT OR Apache) AND BSD -- BSD is always required
    expr = "(MIT OR Apache-2.0) AND BSD-3-Clause"
    assert evaluate_spdx(expr, _only("MIT")) is False
    assert evaluate_spdx(expr, _only("MIT", "BSD-3-Clause")) is True


def test_evaluate_passes_exception_to_predicate():
    seen = []

    def pred(i, e):
        seen.append((i, e))
        return True

    evaluate_spdx("GPL-2.0-only WITH Classpath-exception-2.0", pred)
    assert seen == [("GPL-2.0-only", "Classpath-exception-2.0")]


def test_evaluate_accepts_prebuilt_ast():
    node = parse_spdx("MIT OR ISC")
    assert evaluate_spdx(node, _only("ISC")) is True


# --- syntax errors -------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "MIT AND",
        "OR MIT",
        "MIT OR OR ISC",
        "(MIT",
        "MIT)",
        "()",
        "(MIT OR ISC",
        "MIT WITH",
        "MIT WITH (Classpath-exception-2.0)",
        "MIT WITH AND",
        "(MIT) WITH Classpath-exception-2.0",
        "MIT ISC",
        "MIT,ISC",
        "MIT & ISC",
        "MIT XOR ISC",
    ],
)
def test_malformed_expressions_raise(text):
    with pytest.raises(SPDXParseError):
        parse_spdx(text)


@pytest.mark.parametrize("text", ["MIT and ISC", "MIT or ISC", "MIT with Foo", "MIT Or ISC"])
def test_lowercase_or_mixed_case_operators_are_unknown(text):
    with pytest.raises(SPDXParseError, match="unknown operator"):
        parse_spdx(text)


def test_non_string_expression_raises():
    with pytest.raises(SPDXParseError):
        parse_spdx(None)  # type: ignore[arg-type]
    # the gate itself fails closed instead of raising
    assert evaluate_component(None, LicensePolicy())[0] == FAIL  # type: ignore[arg-type]


def test_excessive_nesting_raises_instead_of_recursing():
    text = "(" * 200 + "MIT" + ")" * 200
    with pytest.raises(SPDXParseError, match="nested too deeply"):
        parse_spdx(text)


def test_syntax_error_is_value_error():
    assert issubclass(SPDXParseError, ValueError)


# --- policy evaluation ----------------------------------------------------------


def test_allowlist_pass_and_fail():
    policy = LicensePolicy(allowlist={"MIT", "Apache-2.0"})
    assert evaluate_component("MIT", policy) == (PASS, ())
    status, reasons = evaluate_component("GPL-3.0-only", policy)
    assert status == FAIL
    assert reasons == ("license not satisfied by allowlist",)


def test_allowlist_or_needs_one_acceptable_option_and_needs_all():
    policy = LicensePolicy(allowlist={"MIT"})
    assert evaluate_component("GPL-3.0-only OR MIT", policy)[0] == PASS
    assert evaluate_component("MIT AND GPL-3.0-only", policy)[0] == FAIL


def test_empty_allowlist_fails_everything():
    policy = LicensePolicy(allowlist=frozenset())
    assert evaluate_component("MIT", policy)[0] == FAIL


def test_no_allowlist_means_not_enforced():
    assert evaluate_component("Anything-1.0", LicensePolicy())[0] == PASS


def test_denylist_blocks_and_or_is_satisfied_by_other_option():
    policy = LicensePolicy(denylist={"SSPL-1.0"})
    assert evaluate_component("SSPL-1.0", policy) == (FAIL, ("license denied by denylist",))
    assert evaluate_component("SSPL-1.0 AND MIT", policy)[0] == FAIL
    assert evaluate_component("SSPL-1.0 OR MIT", policy)[0] == PASS


def test_copyleft_review_flags_copyleft_only_expressions():
    policy = LicensePolicy(copyleft={"GPL-3.0-only"})
    assert evaluate_component("GPL-3.0-only", policy) == (REVIEW, ("requires copyleft review",))
    assert evaluate_component("GPL-3.0-only OR MIT", policy)[0] == PASS
    assert evaluate_component("GPL-3.0-only AND MIT", policy)[0] == REVIEW
    assert evaluate_component("MIT", policy)[0] == PASS


def test_denylist_takes_precedence_over_copyleft_review():
    policy = LicensePolicy(denylist={"AGPL-3.0-only"}, copyleft={"AGPL-3.0-only"})
    assert evaluate_component("AGPL-3.0-only", policy)[0] == FAIL


def test_matching_is_case_insensitive():
    policy = LicensePolicy(allowlist={"mit", "gpl-3.0-only"}, copyleft={"GPL-3.0-ONLY"})
    assert evaluate_component("MIT", policy)[0] == PASS
    assert evaluate_component("gpl-3.0-only", policy)[0] == REVIEW


def test_exception_matches_full_key_or_bare_id():
    policy = LicensePolicy(allowlist={"GPL-2.0-only WITH Classpath-exception-2.0"})
    assert evaluate_component("GPL-2.0-only WITH Classpath-exception-2.0", policy)[0] == PASS
    assert evaluate_component("GPL-2.0-only WITH Other-exception", policy)[0] == FAIL
    policy = LicensePolicy(allowlist={"GPL-2.0-only"})
    assert evaluate_component("GPL-2.0-only WITH Classpath-exception-2.0", policy)[0] == PASS


def test_missing_or_blank_license_fails_closed():
    policy = LicensePolicy(allowlist={"MIT"})
    assert evaluate_component(None, policy) == (FAIL, ("missing license",))
    assert evaluate_component("   ", policy) == (FAIL, ("missing license",))


def test_malformed_license_fails_closed_with_reason():
    status, reasons = evaluate_component("MIT AND", LicensePolicy())
    assert status == FAIL
    assert reasons[0].startswith("malformed license expression:")


def test_unknown_operator_fails_closed_with_reason():
    status, reasons = evaluate_component("MIT and ISC", LicensePolicy(allowlist={"MIT"}))
    assert status == FAIL
    assert "unknown operator" in reasons[0]


def test_policy_normalises_inputs():
    policy = LicensePolicy(allowlist=[" MIT ", "ISC"], denylist=("X",), copyleft=["G"])
    assert policy.allowlist == frozenset({"mit", "isc"})
    assert policy.denylist == frozenset({"x"})
    assert policy.copyleft == frozenset({"g"})


# --- inventories ------------------------------------------------------------------


def test_check_components_keeps_order_and_reports_each_decision():
    policy = LicensePolicy(allowlist={"MIT"}, copyleft={"GPL-3.0-only"})
    inventory = [
        {"name": "a", "version": "1.0", "license": "MIT"},
        {"name": "b", "version": "2.0", "license": "GPL-3.0-only"},
        {"name": "c", "license": "BSD-3-Clause"},
        {"name": "d", "version": "3", "license": None},
    ]
    decisions = check_components(inventory, policy)
    assert [(d.name, d.status) for d in decisions] == [
        ("a", PASS),
        ("b", FAIL),
        ("c", FAIL),
        ("d", FAIL),
    ]
    assert decisions[2].version == ""
    assert decisions[3].reasons == ("missing license",)


def test_inventory_gate_pass_and_fail():
    policy = LicensePolicy(allowlist={"MIT", "ISC"})
    ok = evaluate_inventory([{"name": "a", "license": "MIT"}], policy)
    assert ok.passed is True
    bad = evaluate_inventory(
        [{"name": "a", "license": "MIT"}, {"name": "b", "license": "GPL-3.0-only"}],
        policy,
    )
    assert bad.passed is False
    assert [d.status for d in bad.decisions] == [PASS, FAIL]


def test_inventory_review_blocks_by_default_and_can_be_relaxed():
    policy = LicensePolicy(copyleft={"LGPL-2.1-only"})
    inventory = [{"name": "x", "license": "LGPL-2.1-only"}]
    assert evaluate_inventory(inventory, policy).passed is False
    assert evaluate_inventory(inventory, policy, review_blocks=False).passed is True


def test_empty_inventory_passes():
    result = evaluate_inventory([], LicensePolicy(allowlist={"MIT"}))
    assert result.passed is True
    assert result.decisions == ()
