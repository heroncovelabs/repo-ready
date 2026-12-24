import pytest

from repo_ready.license_gate_m23_b04 import (
    AndNode,
    Component,
    LicenseId,
    LicensePolicy,
    OrNode,
    SPDXError,
    SPDXSyntaxError,
    SPDXUnknownOperatorError,
    evaluate_component,
    evaluate_inventory,
    license_ids,
    parse_spdx,
    satisfies,
)


def test_single_license_and_exception():
    assert parse_spdx("MIT") == LicenseId("MIT")
    assert parse_spdx("GPL-2.0-only WITH Classpath-exception-2.0") == LicenseId(
        "GPL-2.0-only", "Classpath-exception-2.0"
    )


def test_and_binds_tighter_than_or():
    node = parse_spdx("MIT OR Apache-2.0 AND BSD-3-Clause")
    assert node == OrNode(LicenseId("MIT"), AndNode(LicenseId("Apache-2.0"), LicenseId("BSD-3-Clause")))


def test_nested_parentheses_change_precedence():
    node = parse_spdx("(MIT OR GPL-3.0) AND (Apache-2.0 OR BSD-3-Clause)")
    assert isinstance(node, AndNode)
    assert node.left == OrNode(LicenseId("MIT"), LicenseId("GPL-3.0"))
    assert node.right == OrNode(LicenseId("Apache-2.0"), LicenseId("BSD-3-Clause"))


def test_with_binds_to_license_before_and():
    node = parse_spdx("GPL-2.0 WITH Classpath-exception-2.0 AND MIT")
    assert node == AndNode(LicenseId("GPL-2.0", "Classpath-exception-2.0"), LicenseId("MIT"))


def test_license_ids_lists_leaves_in_order():
    node = parse_spdx("(MIT OR GPL-2.0 WITH X-exc) AND Apache-2.0")
    assert license_ids(node) == (
        LicenseId("MIT"),
        LicenseId("GPL-2.0", "X-exc"),
        LicenseId("Apache-2.0"),
    )


def test_satisfies_respects_and_or_semantics():
    allowed = {"mit", "apache-2.0"}
    ok = lambda lic: lic.lower() in allowed
    assert satisfies(parse_spdx("MIT OR GPL-3.0"), ok)
    assert not satisfies(parse_spdx("MIT AND GPL-3.0"), ok)
    assert satisfies(parse_spdx("(MIT AND Apache-2.0) OR GPL-3.0"), ok)
    assert not satisfies(parse_spdx("(MIT OR Apache-2.0) AND GPL-3.0"), ok)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "MIT AND",
        "OR MIT",
        "MIT MIT",
        "(MIT",
        "MIT)",
        "()",
        "(MIT OR)",
        "MIT WITH",
        "MIT WITH AND",
        "(MIT) WITH Classpath-exception-2.0",
        "MIT & Apache-2.0",
        "MIT,Apache-2.0",
        "MIT AND (",
    ],
)
def test_syntax_errors_are_rejected(text):
    with pytest.raises(SPDXSyntaxError):
        parse_spdx(text)


@pytest.mark.parametrize("text", ["MIT and Apache-2.0", "MIT Or BSD-3-Clause", "MIT NOT GPL-3.0", "MIT XOR GPL-3.0", "MIT with X"])
def test_unknown_or_non_canonical_operators_are_rejected(text):
    with pytest.raises(SPDXUnknownOperatorError):
        parse_spdx(text)


def test_non_string_is_rejected():
    with pytest.raises(SPDXSyntaxError):
        parse_spdx(None)  # type: ignore[arg-type]


def test_unknown_operator_error_is_a_spdx_error():
    assert issubclass(SPDXUnknownOperatorError, SPDXError)


ALLOW = LicensePolicy(allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause"}))
DENY = LicensePolicy(deny=frozenset({"AGPL-3.0"}))
COPYLEFT = LicensePolicy(copyleft=frozenset({"GPL-3.0", "AGPL-3.0"}))


def test_allowlist_pass_and_fail():
    assert evaluate_component(Component("a", "MIT"), ALLOW).status == "pass"
    assert evaluate_component(Component("b", "MIT OR GPL-3.0"), ALLOW).status == "pass"
    decision = evaluate_component(Component("c", "MIT AND GPL-3.0"), ALLOW)
    assert decision.status == "fail"
    assert "license not in allowlist" in decision.reasons


def test_allowlist_is_case_insensitive():
    assert evaluate_component(Component("a", "mit"), ALLOW).status == "pass"


def test_denylist_pass_and_fail():
    assert evaluate_component(Component("a", "MIT"), DENY).status == "pass"
    assert evaluate_component(Component("b", "MIT OR AGPL-3.0"), DENY).status == "pass"
    decision = evaluate_component(Component("c", "MIT AND AGPL-3.0"), DENY)
    assert decision.status == "fail"
    assert "license is denylisted" in decision.reasons


def test_copyleft_requires_review_only_when_unavoidable():
    assert evaluate_component(Component("a", "MIT OR GPL-3.0"), COPYLEFT).status == "pass"
    decision = evaluate_component(Component("b", "GPL-3.0 AND MIT"), COPYLEFT)
    assert decision.status == "review"
    assert "copyleft license requires review" in decision.reasons


def test_fail_takes_precedence_over_review():
    policy = LicensePolicy(allow=frozenset({"MIT"}), copyleft=frozenset({"GPL-3.0"}))
    assert evaluate_component(Component("a", "GPL-3.0"), policy).status == "fail"


def test_combined_policies_all_must_pass():
    policy = LicensePolicy(allow=frozenset({"MIT", "GPL-3.0"}), deny=frozenset({"GPL-3.0"}))
    assert evaluate_component(Component("a", "MIT"), policy).status == "pass"
    assert evaluate_component(Component("b", "GPL-3.0"), policy).status == "fail"


def test_malformed_expression_fails_closed_per_component():
    decision = evaluate_component(Component("bad", "MIT AND"), ALLOW)
    assert decision.status == "fail"
    assert decision.reasons[0].startswith("malformed expression")


def test_unknown_operator_fails_closed_per_component():
    decision = evaluate_component(Component("bad", "MIT and GPL-3.0"), DENY)
    assert decision.status == "fail"
    assert decision.reasons[0].startswith("malformed expression")


def test_empty_policy_is_rejected():
    with pytest.raises(ValueError):
        LicensePolicy()


def test_inventory_report_passes_only_when_all_pass():
    inventory = [
        Component("core", "MIT"),
        Component("dep", "Apache-2.0 OR GPL-3.0"),
    ]
    report = evaluate_inventory(inventory, ALLOW)
    assert report.passed
    assert [d.name for d in report.decisions] == ["core", "dep"]
    assert all(d.status == "pass" for d in report.decisions)


def test_inventory_report_collects_per_component_failures():
    inventory = [
        Component("ok", "MIT"),
        Component("gpl", "GPL-3.0"),
        Component("broken", "MIT OR"),
    ]
    report = evaluate_inventory(inventory, ALLOW)
    assert not report.passed
    statuses = {d.name: d.status for d in report.decisions}
    assert statuses == {"ok": "pass", "gpl": "fail", "broken": "fail"}


def test_empty_inventory_passes():
    assert evaluate_inventory([], ALLOW).passed
