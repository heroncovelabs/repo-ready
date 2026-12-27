import pytest

from repo_ready.license_gate_d27o10c_196 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    Component,
    License,
    Or,
    Policy,
    SpdxSyntaxError,
    evaluate_expression,
    evaluate_inventory,
    parse_spdx,
)

POLICY = Policy.from_lists(
    allowed=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denied=["AGPL-3.0-only", "GPL-2.0-only"],
    copyleft_review=["LGPL-2.1-only", "MPL-2.0", "MIT"],
)


def decide(expr: str) -> str:
    return evaluate_expression(expr, POLICY)[0]


# --- C1: parsing and structure -------------------------------------------------

def test_parse_single_license_id():
    assert parse_spdx("MIT") == License("MIT")


def test_parse_with_exception_builds_license_with_exception():
    assert parse_spdx("GPL-2.0-only WITH Classpath-exception-2.0") == License(
        "GPL-2.0-only", "Classpath-exception-2.0"
    )


def test_and_binds_tighter_than_or_in_tree_shape():
    # A OR B AND C  ==  A OR (B AND C)
    tree = parse_spdx("MIT OR Apache-2.0 AND BSD-3-Clause")
    assert tree == Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause")))


def test_parentheses_override_precedence_in_tree_shape():
    tree = parse_spdx("(MIT OR Apache-2.0) AND BSD-3-Clause")
    assert tree == And(Or(License("MIT"), License("Apache-2.0")), License("BSD-3-Clause"))


# --- C4: nested AND/OR precedence ---------------------------------------------

def test_nested_precedence_or_of_and_passes_via_or_branch():
    # (AGPL OR MIT) AND Apache: AGPL denied, MIT review -> AND of review & allow -> review
    assert decide("AGPL-3.0-only OR MIT AND Apache-2.0") == REVIEW


def test_precedence_unparenthesised_and_inside_or_takes_best_branch():
    # MIT OR (AGPL AND Apache): MIT is review, the AND branch is deny; OR takes best.
    assert decide("AGPL-3.0-only AND Apache-2.0 OR MIT") == REVIEW


def test_nested_parentheses_and_or_combination_allows():
    assert decide("(BSD-3-Clause OR AGPL-3.0-only) AND (Apache-2.0 OR GPL-2.0-only)") == ALLOW


def test_nested_and_inside_or_inside_and_denies_when_all_branches_forbidden():
    # ((AGPL AND MIT) OR (GPL AND Apache)) AND Apache
    # Left group: AGPL is deny, so every AND containing it is deny; OR of denies is deny.
    expr = "((AGPL-3.0-only AND MIT) OR (GPL-2.0-only AND Apache-2.0)) AND Apache-2.0"
    tree = parse_spdx(expr)
    assert isinstance(tree, And)
    assert isinstance(tree.left, Or)
    assert decide(expr) == DENY


# --- C4: WITH exceptions --------------------------------------------------------

def test_whole_with_expression_allowed_although_base_denied():
    assert decide("GPL-2.0-only WITH Classpath-exception-2.0") == ALLOW


def test_base_license_alone_still_denied():
    assert decide("GPL-2.0-only") == DENY


def test_with_expression_without_whole_entry_falls_back_to_base_license():
    # GPL-2.0-only is denied; no whole entry for the GCC exception -> base decides.
    assert decide("GPL-2.0-only WITH GCC-exception-3.1") == DENY


def test_unlisted_whole_expression_falls_back_to_base_review_decision():
    # No whole entry for "MIT WITH LLVM-exception"; MIT alone is on the review list.
    assert decide("MIT WITH LLVM-exception") == REVIEW


def test_whole_expression_entry_overrides_base_even_when_base_is_on_allow_list():
    policy = Policy.from_lists(allowed=["Apache-2.0"], denied=["Apache-2.0 WITH Bad-exc"])
    assert evaluate_expression("Apache-2.0 WITH Bad-exc", policy)[0] == DENY
    assert evaluate_expression("Apache-2.0 WITH Other-exc", policy)[0] == ALLOW


def test_with_operator_is_case_insensitive_and_exception_matches_lowercase_key():
    assert decide("gpl-2.0-only with classpath-EXCEPTION-2.0") == ALLOW


def test_with_requires_license_id_not_parenthesised_group():
    with pytest.raises(SpdxSyntaxError):
        parse_spdx("(MIT OR Apache-2.0) WITH Classpath-exception-2.0")


# --- Policy decisions -----------------------------------------------------------

def test_policy_pass_single_allowed_license():
    assert decide("Apache-2.0") == ALLOW


def test_policy_fail_denylisted_license():
    assert decide("AGPL-3.0-only") == DENY


def test_policy_fail_license_on_no_list_is_denied():
    assert decide("WTFPL") == DENY


def test_policy_review_for_copyleft_review_list():
    assert decide("LGPL-2.1-only") == REVIEW


def test_denylist_wins_over_other_lists():
    policy = Policy.from_lists(allowed=["X-1.0"], denied=["X-1.0"], copyleft_review=["X-1.0"])
    assert evaluate_expression("X-1.0", policy)[0] == DENY


def test_or_takes_best_of_parts_so_mixed_forbidden_and_unknown_is_denied():
    assert decide("AGPL-3.0-only OR WTFPL") == DENY


def test_or_with_one_allowed_half_passes():
    assert decide("AGPL-3.0-only OR Apache-2.0") == ALLOW


def test_and_takes_worst_of_parts():
    assert decide("Apache-2.0 AND LGPL-2.1-only") == REVIEW
    assert decide("Apache-2.0 AND WTFPL") == DENY


def test_ids_match_case_insensitively():
    assert decide("apache-2.0") == ALLOW
    assert decide("agpl-3.0-only") == DENY


def test_evaluate_inventory_per_component_decisions_and_overall_fail():
    report = evaluate_inventory(
        [
            Component("a", "MIT"),
            Component("b", "LGPL-2.1-only"),
            Component("c", "AGPL-3.0-only"),
        ],
        POLICY,
    )
    got = {d.name: d.decision for d in report.decisions}
    assert got == {"a": REVIEW, "b": REVIEW, "c": DENY}
    assert report.overall == DENY
    assert not report.passed


def test_evaluate_inventory_passes_when_all_allowed():
    report = evaluate_inventory(
        [Component("a", "Apache-2.0"), {"name": "b", "license": "BSD-3-Clause OR MIT"}],
        POLICY,
    )
    assert report.passed
    assert report.overall == ALLOW
    assert [d.decision for d in report.decisions] == [ALLOW, ALLOW]


def test_evaluate_inventory_review_is_not_a_pass():
    report = evaluate_inventory([Component("a", "LGPL-2.1-only")], POLICY)
    assert report.overall == REVIEW
    assert not report.passed


def test_evaluate_inventory_reasons_are_per_component_and_nonempty():
    report = evaluate_inventory([Component("a", "Apache-2.0")], POLICY)
    assert report.decisions[0].reason
    assert report.decisions[0].name == "a"


def test_policy_rejects_blank_ids():
    with pytest.raises(ValueError):
        Policy.from_lists(allowed=["  "])


# --- C3 / C4: syntax errors fail closed -----------------------------------------

@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        "MIT AND",
        "AND MIT",
        "MIT OR OR Apache-2.0",
        "(MIT",
        "MIT)",
        "()",
        "MIT XOR Apache-2.0",
        "MIT NOT Apache-2.0",
        "MIT WITH",
        "MIT WITH WITH foo",
        "MIT Apache-2.0",
        "MIT/Apache",
        "MIT & Apache-2.0",
        "GPL-2.0-only WITH (Classpath-exception-2.0)",
    ],
)
def test_syntax_error_raises_dedicated_error(bad):
    with pytest.raises(SpdxSyntaxError):
        parse_spdx(bad)


def test_syntax_error_is_value_error_subclass():
    assert issubclass(SpdxSyntaxError, ValueError)


def test_non_string_expression_raises_dedicated_error():
    with pytest.raises(SpdxSyntaxError):
        parse_spdx(None)  # type: ignore[arg-type]


def test_evaluate_expression_propagates_syntax_error():
    with pytest.raises(SpdxSyntaxError):
        evaluate_expression("MIT XOR Apache-2.0", POLICY)


def test_inventory_denies_malformed_component_and_still_judges_others():
    report = evaluate_inventory(
        [
            Component("bad", "MIT XOR Apache-2.0"),
            Component("missing", None),
            Component("empty", "   "),
            Component("good", "Apache-2.0"),
        ],
        POLICY,
    )
    got = {d.name: d.decision for d in report.decisions}
    assert got == {"bad": DENY, "missing": DENY, "empty": DENY, "good": ALLOW}
    assert "malformed" in report.decisions[0].reason
    assert "missing" in report.decisions[1].reason
    assert report.overall == DENY
    assert not report.passed


def test_inventory_missing_license_is_denied_with_reason():
    report = evaluate_inventory([Component("x", None)], POLICY)
    assert report.decisions[0].decision == DENY
    assert report.decisions[0].reason
